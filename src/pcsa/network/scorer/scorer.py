"""pcsa-modeling's network as the scorer of Champions Gym's lookahead player (Champions Gym's contracts/SCORER.md):

    player: "lookahead@worlds=5,blend=0.8"
    player_args: {scorer: "pcsa.network.scorer:Scorer", scorer_args: {checkpoint: "assets/models/....pt"}}

One call gets every position of one decision: per world its history entries (our earlier requests, observed with
the world's builds), its root (our Battle at the request, the opponent's rows filled with the world's builds), the
between positions (our replace requests inside a searched line) and its leaves, the positions the search steps to. A
root's and a leaf's value is the network's value head; the odds of their 14 actions are the opponent head's at the
roots (not capped), zeros elsewhere. History entries and between positions are not read: their values are 0.

The network reads the last 16 decisions of our seat, so each position is passed as it was trained, a fresh causal
pass over its window: a root's window is its world's last 15 earlier requests and the root; a leaf's is the last 16
of its world's earlier requests, the root, the between positions of its line in order (`prev` followed back from the
leaf), and the leaf. Leaves and between positions are stepped over kept keys and values of the decisions before them
(windows.py). The earlier requests are the history entries Champions Gym puts in the batch (`history`, by default the
window less one). With `history` 0 they come from the scorer's own store of the roots it was shown (history.py),
which misses every request lookahead answered without a search.

SCORER.md 0.4 (Champions Gym 0.9.0.dev5, a batch with `call`): the answer is a dict with `values`, `odds`, `ours` and
`notes`; the opponent's odds and our own (`ours`, the network's policy, 0 off the mask) are given at every root and
leaf, as a search deeper than one turn reads them at the positions it searches further. Its calls 2 and up hold the
leaves one turn further, each naming its parent in an earlier call; their windows are rebuilt from the calls kept for
the decision (deeper.py). A batch of 0.3 (no `call`, Champions Gym 0.9.0.dev4) gets the tuple, odds at the roots only.
"""

from __future__ import annotations

import os
import threading
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import Tensor

from pcsa.common.clock import precise_now

from . import checkpoint as ckpt
from . import contract, heads, model
from .batch import Batch, _get
from .contract import ACTIONS, INPUTS
from .deeper import Decision
from .history import SAME_REQUEST, History
from .windows import Windows

ARRAYS = ("rows", "row_ids", "field", "last", "last_ids", "mask", "opp_prior", "opp_preview", "opp_preview_seen")
CHUNK = 256  # leaves or between positions stepped together
PREVIEW_CHUNK = 1024  # team preview positions through the network together
NO_CHOICE = 3  # obs kind of a leaf where we have no choice (SCORER.md section 6)
SOFT_MARGIN = 0.1  # the top and bottom tenth of the scale take every value beyond it, in order


def soft_clip(values: np.ndarray, lo: float, hi: float, margin: float = SOFT_MARGIN) -> np.ndarray:
    """Values on [lo, hi] in their order: those inside the scale's outer `margin` unchanged, those in or beyond it
    squeezed into it (rationally, so 1.2 and 3.0 still differ in float32). An unbounded value head clipped hard to the
    scale gave every action the same 1.0 and lookahead took the first (run 20261204-172904-run battle 2 turn 5: Wave
    Crash, resisted, over a super effective Ice Punch on Mega Altaria)."""
    span = (hi - lo) / 2 * margin  # a tenth of each half: 0.9 to 1.0 on -1..1
    top, bottom = hi - span, lo + span
    above = np.maximum(values - top, 0.0) / span
    below = np.maximum(bottom - values, 0.0) / span
    squeezed = np.where(values > top, top + span * above / (1.0 + above), values)
    return np.where(values < bottom, bottom - span * below / (1.0 + below), squeezed)


def call_notes(last: dict[str, Any]) -> dict[str, Any]:
    """A call's notes from `Scorer.last`, plain ints and floats: its leaves, those reached through a played
    replacement (`after`) and those where we have no choice (`no_choice`), its between positions, the shortest and
    longest history of its worlds, and the ms embedding the positions and in the network after that; with SCORER.md
    0.4 also the call of the decision (`call`)."""
    lengths = list(last.get("history", {}).values()) or [0]
    net_ms = last.get("history_ms", 0.0) + last.get("transformer_ms", 0.0)
    return {"leaves": int(last.get("leaves", 0)), "after": int(last.get("leaves_after", 0)),
            "no_choice": int(last.get("leaves_no_choice", 0)), "between": int(last.get("between", 0)),
            "history": [int(min(lengths)), int(max(lengths))],
            "embed_ms": round(float(last.get("embed_ms", 0.0)), 2), "net_ms": round(float(net_ms), 2),
            **({"call": int(last["call_of_decision"])} if last.get("call_of_decision") else {})}  # fmt: skip


class Scorer:
    """`score(batch) -> (values [N], odds [N, 14], notes)` and `observe(batch)`, as SCORER.md sections 4 and 8 ask;
    one lock around every call. `history`: earlier requests asked of Champions Gym per world, by default the network's
    window less one (15); 0 keeps the roots in the scorer's own store (`memory`) instead. On cpu the constructor sets
    torch's thread count for the whole process (`torch.set_num_threads`), shared by every other torch user there.
    `counts` and `last` hold what the calls did, for logs and tests; the third value `score` returns,
    `call_notes(last)`, is what Champions Gym puts in the reply (`notes.search.scorer.notes`)."""

    chunk = CHUNK

    def __init__(self, checkpoint: str | None = None, device: str = "cpu", threads: int = 4,
                 net: model.Net | None = None, history: int | None = None) -> None:  # fmt: skip
        if device == "cpu":
            torch.set_num_threads(int(threads))
        if net is None:
            if checkpoint is None:
                raise ValueError("a checkpoint or a network is needed")
            net, _ = ckpt.load(checkpoint, device)
        self.net, self.device = net.to(device).eval(), torch.device(device)
        self.window = int(net.cfg.window)
        self.windows = Windows(self.net)
        self.scale = (-1.0, 1.0)
        self.history = self.window - 1 if history is None else int(history)
        self.memory = History(keep=self.window)  # one more than a root reads: a request asked again replaces one
        self.decision = Decision(self.window)  # the calls of the decision under way (SCORER.md 0.4)
        self.lock = threading.Lock()
        self.counts: Counter = Counter()
        self.last: dict[str, Any] = {}
        c = contract.cg_contract()
        self.info = {
            "contract": c["contract"], "layout_hash": net.layout.hash,
            "shapes": {k: list(c["shapes"][k]) for k in ARRAYS}, "vocab": c["vocab"],
            "model_id": os.path.abspath(checkpoint) if checkpoint else "untrained",
            "model_hash": ckpt.file_hash(checkpoint) if checkpoint else None, "window": self.window,
        }  # fmt: skip

    # Calls -------------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def score(self, batch: Any) -> Any:  # the 0.3 tuple (values, odds, notes) or the 0.4 dict
        """Every position's value on `scale` (a value that is not finite stays so; 0 at history entries and between
        positions), the odds of their 14 actions (at the roots; with SCORER.md 0.4 at the leaves too; zeros elsewhere)
        and the call's notes (`call_notes`). With 0.4 a dict that also has `ours`, our 14 actions' odds."""
        if bool(_get(batch, "preview")):
            return self._preview(batch)
        with self.lock:
            b = Batch.read(batch)
            values, odds, ours = self._score(b) if len(b.root) else self._nothing(b)
        lo, hi = self.scale
        values = np.where(np.isfinite(values), soft_clip(values, lo, hi), values).astype(np.float32)
        values[b.entry | b.between] = 0.0  # not read
        notes = call_notes(self.last if len(b.root) else {})
        if not b.call:  # SCORER.md 0.3: no `ours`, the tuple
            return values, odds.astype(np.float32), notes
        return {"values": values, "odds": odds.astype(np.float32), "ours": ours.astype(np.float32), "notes": notes}

    def _preview(self, batch: Any) -> dict[str, Any]:
        """SCORER.md 0.5 team preview (CG 0.9.0.dev7): every position a pairing's first turn request, many roots per
        world and no history; one value each, as a game's first decision, in chunks. Odds are not read (zeros)."""
        source = _get(batch, "obs")
        source = batch if source is None else source
        obs = {k: np.asarray(_get(source, k)) for k in INPUTS}
        n = len(obs["mask"])
        values = np.zeros(n, np.float32)
        start = precise_now()
        with self.lock:
            for lo in range(0, n, PREVIEW_CHUNK):
                part = {k: v[lo : lo + PREVIEW_CHUNK] for k, v in obs.items()}
                value = self.net(self._inputs(part))["value"]  # no history: each row a game's first decision
                values[lo : lo + PREVIEW_CHUNK] = (torch.tanh(value) if self.net.cfg.bounded else value).cpu().numpy()
        bottom, top = self.scale
        values = np.where(np.isfinite(values), soft_clip(values, bottom, top), values).astype(np.float32)
        zeros = np.zeros((n, ACTIONS), np.float32)
        notes = {"preview": n, "net_ms": round((precise_now() - start) * 1000.0, 2)}
        return {"values": values, "odds": zeros, "ours": zeros.copy(), "notes": notes}

    def _nothing(self, b: Batch) -> tuple[np.ndarray, ...]:
        """An empty call: nothing to score; a deeper one still counts as the decision's next call."""
        if b.deeper:
            self.decision.follows(b)
            self.decision.later(b, torch.zeros(0, 0))
        return np.zeros(0, np.float32), np.zeros((0, ACTIONS), np.float32), np.zeros((0, ACTIONS), np.float32)

    def _score(self, b: Batch) -> tuple[np.ndarray, ...]:
        at = [precise_now()]
        if b.deeper:
            self.decision.follows(b)
        x, moves = self.net.embed(self._inputs(b.obs))
        at.append(precise_now())
        if b.deeper:
            parent = b.parent
            assert parent is not None  # Batch.check: a deeper call names every position's parent
            parents = np.unique(parent).tolist()
            seqs, owner, history = self.decision.sequences(parents), np.searchsorted(parents, parent), None
        else:
            history_tokens = self._histories(b, x)
            seqs, owner = self._root_sequences(b, x, history_tokens), b.world
            history = {w: len(h) for w, h in zip(b.worlds, history_tokens, strict=True)}
        at.append(precise_now())
        values, odds, ours = self._evaluate(b, x, moves, seqs, owner)
        at.append(precise_now())
        if b.deeper:
            self.decision.later(b, x)
        elif history is not None:
            self.decision.first(b, x, seqs, history)
        self._count(b, history if history is not None else self.decision.history, "calls", at)
        return values, odds, ours

    @torch.no_grad()
    def observe(self, batch: Any) -> None:
        """A request answered without a search: its roots join the scorer's own store (with `history` 0). Champions
        Gym's binding does not call it, as it sends the history; nothing to do then."""
        with self.lock:
            b = Batch.read(batch)
            if not len(b.root) or self.history:
                return
            at = [precise_now()]
            x, _ = self.net.embed(self._inputs(b.obs))
            at.append(precise_now())
            hist = self._histories(b, x)
            at.append(precise_now())
            self._count(b, {w: len(h) for w, h in zip(b.worlds, hist, strict=True)}, "observed", at + at[-1:])

    def _histories(self, b: Batch, x: Tensor) -> list[list[Tensor]]:
        """Each world's earlier requests' tokens, oldest first. The one place that says where history comes from:
        with `history` the batch's history entries (SCORER.md section 7), else the scorer's own store of roots, which
        then keeps this call's roots for the next call. x: every position's tokens [N, 8, d]."""
        if self.history:
            return [list(x[self._index(b.entries(w))].unbind(0)) for w in range(len(b.worlds))]
        roots = b.roots()
        arrays = [{k: b.obs[k][r].copy() for k in SAME_REQUEST} for r in roots.tolist()]
        return self.memory.advance(b.battle_key, b.turn, b.worlds, arrays, x[self._index(roots)])

    def _inputs(self, obs: dict[str, np.ndarray], keys: Sequence[str] = INPUTS) -> dict[str, Tensor]:
        """The arrays as tensors; a read-only array (the binding's views) is copied first."""
        out = {}
        for k in keys:
            a = np.ascontiguousarray(obs[k])
            out[k] = torch.from_numpy(a if a.flags.writeable else a.copy()).to(self.device)
        return out

    def _index(self, rows: np.ndarray) -> Tensor:
        return torch.as_tensor(rows, dtype=torch.long, device=self.device)

    def _count(self, b: Batch, history: dict[str, int], call: str, at: list[float]) -> None:
        """`at`: the clock before embedding, after it, after the histories, after the transformer and heads. Leaves
        are also counted by how they were reached: `leaves_after` through replacements played on, `leaves_no_choice`
        at a turn where we have no choice (a window training never made: such turns are no request of ours)."""
        ms = [1000 * (t1 - t0) for t0, t1 in zip(at, at[1:], strict=False)]
        roots, entries = int(b.root.sum()), int(b.entry.sum())
        leaves = b.leaves() if call == "calls" else np.zeros(len(b.root), bool)
        between = int(b.between.sum()) if call == "calls" else 0
        counts = {"positions": roots + entries + between + int(leaves.sum()), "roots": roots,
                  "leaves": int(leaves.sum()), "between": between,
                  "leaves_after": int((leaves & (b.after > 0)).sum()), "history_entries": entries,
                  "leaves_no_choice": int((leaves & (b.kind == NO_CHOICE)).sum())}  # fmt: skip
        self.counts.update({call: 1, **counts})
        self.last = {"call": call, **counts, "history": dict(history), "call_of_decision": b.call,
                     "embed_ms": ms[0], "history_ms": ms[1], "transformer_ms": ms[2]}  # fmt: skip

    # The network -------------------------------------------------------------------------------------------------
    def _root_sequences(self, b: Batch, x: Tensor, hist: list[list[Tensor]]) -> list[Tensor]:
        """Each world's sequence: its last `window - 1` earlier requests and its root [L, S, d]."""
        out = []
        for w, r in enumerate(b.roots().tolist()):
            h = min(len(hist[w]), self.window - 1)
            out.append(torch.cat([torch.stack(hist[w][len(hist[w]) - h :]), x[r][None]]) if h else x[r][None])
        return out

    def _evaluate(self, b: Batch, x: Tensor, moves: Tensor, seqs: list[Tensor],
                  owner: np.ndarray) -> tuple[np.ndarray, ...]:  # fmt: skip
        """Values [N], their odds [N, 14] and ours [N, 14]: each root and leaf read after its window (windows.py), a
        leaf after the sequence `owner` names (call 1: its world's; deeper: its parent's). Their odds at the roots
        only and no odds of ours for a batch of 0.3."""
        n = len(x)
        leaves = np.flatnonzero(b.leaves())
        out = torch.zeros_like(x)
        if len(leaves) or not b.deeper:
            chains = [b.chain(row) for row in leaves.tolist()]
            seq_out, leaf_out = self.windows.run(seqs, x[self._index(leaves)], owner[leaves].tolist(), chains, x,
                                                 self.chunk)  # fmt: skip
            out[self._index(leaves)] = leaf_out
            if not b.deeper:
                out[self._index(b.roots())] = seq_out
        read = np.flatnonzero(b.leaves() | b.root)
        values, odds, ours = (
            np.zeros(n, np.float32),
            np.zeros((n, ACTIONS), np.float32),
            np.zeros((n, ACTIONS), np.float32),
        )
        if not len(read):
            return values, odds, ours
        tokens = out[self._index(read)]
        value = self.net.value(tokens[:, model.FIELD])[:, 0]
        values[read] = (torch.tanh(value) if self.net.cfg.bounded else value).cpu().numpy()
        arrays = self._inputs(
            {k: b.obs[k][read] for k in ("rows", "mask", "opp_prior")}, ("rows", "mask", "opp_prior")
        )
        prior, at = arrays["opp_prior"].float(), self._index(read)
        if b.call:
            theirs, mine = heads.both_odds(self.net, tokens, moves[at], arrays["rows"], arrays["mask"], prior)
            odds[read], ours[read] = theirs.cpu().numpy(), mine.cpu().numpy()
        else:  # SCORER.md 0.3 reads their odds at the roots only
            roots = b.root[read]
            odds[read[roots]] = heads.opp_odds(self.net, tokens[roots], moves[at][roots], prior[roots]).cpu().numpy()
        return values, odds, ours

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
"""

from __future__ import annotations

import os
import threading
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from pcsa.common.clock import precise_now

from . import checkpoint as ckpt
from . import contract, decide, model
from .batch import Batch
from .contract import ACTIONS, INPUTS, OPP_ACTIVE, OWN_ROWS, REAL_ACTIONS, ROWS
from .history import SAME_REQUEST, History
from .windows import Windows

ARRAYS = ("rows", "row_ids", "field", "last", "last_ids", "mask", "opp_prior", "opp_preview", "opp_preview_seen")
CHUNK = 256  # leaves or between positions stepped together
NO_CHOICE = 3  # obs kind of a leaf where we have no choice (SCORER.md section 6)


def call_notes(last: dict[str, Any]) -> dict[str, Any]:
    """A call's notes from `Scorer.last`, plain ints and floats: its leaves, those reached through a played
    replacement (`after`) and those where we have no choice (`no_choice`), its between positions, the shortest and
    longest history of its worlds, and the ms embedding the positions and in the network after that."""
    lengths = list(last.get("history", {}).values()) or [0]
    net_ms = last.get("history_ms", 0.0) + last.get("transformer_ms", 0.0)
    return {"leaves": int(last.get("leaves", 0)), "after": int(last.get("leaves_after", 0)),
            "no_choice": int(last.get("leaves_no_choice", 0)), "between": int(last.get("between", 0)),
            "history": [int(min(lengths)), int(max(lengths))],
            "embed_ms": round(float(last.get("embed_ms", 0.0)), 2), "net_ms": round(float(net_ms), 2)}  # fmt: skip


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
    def score(self, batch: Any) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Every position's value on `scale` (a value that is not finite stays so; 0 at history entries and between
        positions), at the roots the odds of their 14 actions (zeros elsewhere), and the call's notes
        (`call_notes`)."""
        with self.lock:
            b = Batch.read(batch)
            if not len(b.root):
                return np.zeros(0, np.float32), np.zeros((0, ACTIONS), np.float32), call_notes({})
            at = [precise_now()]
            x, moves = self.net.embed(self._inputs(b.obs))
            at.append(precise_now())
            hist = self._histories(b, x)
            at.append(precise_now())
            values, odds = self._evaluate(b, x, moves, hist)
            at.append(precise_now())
            self._count(b, hist, "calls", at)
        lo, hi = self.scale
        values = np.where(np.isfinite(values), np.clip(values, lo, hi), values).astype(np.float32)
        values[b.entry | b.between] = 0.0  # not read
        return values, odds.astype(np.float32), call_notes(self.last)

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
            self._count(b, hist, "observed", at + at[-1:])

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

    def _count(self, b: Batch, hist: list[list[Tensor]], call: str, at: list[float]) -> None:
        """`at`: the clock before embedding, after it, after the histories, after the transformer and heads. Leaves
        are also counted by how they were reached: `leaves_after` through replacements played on, `leaves_no_choice`
        at a turn where we have no choice (a window training never made: such turns are no request of ours)."""
        ms = [1000 * (t1 - t0) for t0, t1 in zip(at, at[1:], strict=False)]
        roots, entries = len(b.worlds), int(b.entry.sum())
        leaves = b.leaves() if call == "calls" else np.zeros(len(b.root), bool)
        between = int(b.between.sum()) if call == "calls" else 0
        counts = {"positions": roots + entries + between + int(leaves.sum()), "roots": roots,
                  "leaves": int(leaves.sum()), "between": between,
                  "leaves_after": int((leaves & (b.after > 0)).sum()), "history_entries": entries,
                  "leaves_no_choice": int((leaves & (b.kind == NO_CHOICE)).sum())}  # fmt: skip
        self.counts.update({call: 1, **counts})
        self.last = {"call": call, **counts, "history": {w: len(h) for w, h in zip(b.worlds, hist, strict=True)},
                     "embed_ms": ms[0], "history_ms": ms[1], "transformer_ms": ms[2]}  # fmt: skip

    # The network -------------------------------------------------------------------------------------------------
    def _evaluate(self, b: Batch, x: Tensor, moves: Tensor, hist: list[list[Tensor]]) -> tuple[np.ndarray, ...]:
        """Values [N] and odds [N, 14]: each root and leaf read after its window (windows.py)."""
        n, s, d = x.shape
        roots = self._index(b.roots())
        seqs = []
        for w, earlier in enumerate(hist):
            h = min(len(earlier), self.window - 1)
            seqs.append(torch.cat([torch.stack(earlier[len(earlier) - h :]), x[roots[w]][None]]) if h
                        else x[roots[w]][None])  # fmt: skip
        leaves = np.flatnonzero(b.leaves())
        leaves_t = self._index(leaves)
        chains = [b.chain(row) for row in leaves.tolist()]
        root_out, leaf_state = self.windows.run(seqs, x[leaves_t], b.world[leaves].tolist(), chains, x, self.chunk)
        state = torch.zeros(n, d, device=self.device)  # history entries and between positions keep 0: not read
        state[leaves_t] = leaf_state
        state[roots] = root_out[:, model.FIELD]
        values = self.net.value(state)[:, 0]
        values = torch.tanh(values) if self.net.cfg.bounded else values
        odds = torch.zeros(n, ACTIONS, device=self.device)
        prior = self._inputs({"opp_prior": b.obs["opp_prior"][b.roots()]}, ("opp_prior",))["opp_prior"].float()
        odds[roots] = self._opp_odds(root_out, moves[roots], prior)
        return values.cpu().numpy(), odds.cpu().numpy()

    def _opp_odds(self, out: Tensor, moves: Tensor, prior: Tensor) -> Tensor:
        """The opponent head of Net.forward on the roots' tokens [W, 8, d] and move slots [W, 6, 4, d]: the odds of
        their 14 actions, not capped (0 where the prior is 0; even when the prior is all 0)."""
        net = self.net
        pokemon, state = out[:, 1 : 1 + ROWS], out[:, model.FIELD]
        theirs = pokemon[:, OPP_ACTIVE], moves[:, OPP_ACTIVE], pokemon[:, OWN_ROWS:]
        u_opp = net._action_vectors(*theirs, net.opp_move, net.opp_switch)
        scale = net.cfg.act**-0.5
        logits = F.pad((net.opp_query(state)[:, None] * u_opp).sum(-1) * scale, (0, ACTIONS - REAL_ACTIONS))
        _, logp, _ = decide.opp_distribution(logits, prior, net.cfg.max_prob)
        return logp.exp()

"""The network trained in network/ as the scorer of Champions Gym's lookahead player (contracts/SCORER.md); it is
configured by cg.player and cg.player_args in config/agent.yaml.

One call holds every position of one decision: per world its history entries, root, between positions and leaves.
Roots and leaves get the value and both action heads, each read as the newest decision of its causal window
(windows.py); history entries and between positions get 0. Deeper calls rebuild windows from earlier ones (deeper.py).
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
from .windows import Windows

ARRAYS = ("rows", "row_ids", "field", "last", "last_ids", "mask", "opp_prior", "opp_preview", "opp_preview_seen")
# Leaves or between positions stepped together. 2048 (18 Dec 2026): on a three-deep turn of 65,600 positions the
# network's time fell from 7.2 s at 256 to 5.1 s (12 threads), the scores equal to 1e-8; 4096 was no faster.
CHUNK = 2048
PREVIEW_CHUNK = 1024  # team preview positions through the network together
NO_CHOICE = 3  # obs kind of a leaf where we have no choice (SCORER.md section 6)
SOFT_MARGIN = 0.1  # the top and bottom tenth of the scale take every value beyond it, in order


def soft_clip(values: np.ndarray, lo: float, hi: float, margin: float = SOFT_MARGIN) -> np.ndarray:
    """Values squeezed into [lo, hi] keeping their order: the outer `margin` takes everything beyond it, so values
    past the scale still differ (a hard clip made every action tie at the top and lookahead took the first)."""
    span = (hi - lo) / 2 * margin  # a tenth of each half: 0.9 to 1.0 on -1..1
    top, bottom = hi - span, lo + span
    above = np.maximum(values - top, 0.0) / span
    below = np.maximum(bottom - values, 0.0) / span
    squeezed = np.where(values > top, top + span * above / (1.0 + above), values)
    return np.where(values < bottom, bottom - span * below / (1.0 + below), squeezed)


def call_notes(last: dict[str, Any]) -> dict[str, Any]:
    """A call's notes from `Scorer.last` as plain numbers: leaf and between counts, history lengths, timings and the
    call of the decision."""
    lengths = list(last.get("history", {}).values()) or [0]
    net_ms = last.get("history_ms", 0.0) + last.get("transformer_ms", 0.0)
    return {"leaves": int(last.get("leaves", 0)), "after": int(last.get("leaves_after", 0)),
            "no_choice": int(last.get("leaves_no_choice", 0)), "between": int(last.get("between", 0)),
            "history": [int(min(lengths)), int(max(lengths))],
            "embed_ms": round(float(last.get("embed_ms", 0.0)), 2), "net_ms": round(float(net_ms), 2),
            **({"call": int(last["call_of_decision"])} if last.get("call_of_decision") else {})}  # fmt: skip


class Scorer:
    """`score(batch) -> {values [N], odds [N, 14], ours [N, 14], notes}` (SCORER.md sections 4 and 8), one call at a
    time. `history`: earlier requests per world, 1 to window - 1 (default). On cpu the constructor sets torch's
    thread count for the whole process."""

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
        self.reach = net.reach  # earlier requests a decision's outputs can depend on
        self.windows = Windows(self.net)
        self.scale = (-1.0, 1.0)
        self.history = self.window - 1 if history is None else int(history)
        if not 1 <= self.history <= self.reach:
            raise ValueError(f"history: 1 to {self.reach} earlier requests, not {self.history}")
        self.decision = Decision(self.reach + 1)  # the calls of the decision under way (SCORER.md 0.4)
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
    def score(self, batch: Any) -> dict[str, Any]:
        """Every position's value on `scale` (0 at history entries and between positions), their and our action odds
        at roots and leaves (zeros elsewhere), and the call's notes."""
        if bool(_get(batch, "preview")):
            return self._preview(batch)
        with self.lock:
            b = Batch.read(batch)
            values, odds, ours = self._score(b) if len(b.root) else self._nothing(b)
        lo, hi = self.scale
        values = np.where(np.isfinite(values), soft_clip(values, lo, hi), values).astype(np.float32)
        values[b.entry | b.between] = 0.0  # not read
        notes = call_notes(self.last if len(b.root) else {})
        return {"values": values, "odds": odds.astype(np.float32), "ours": ours.astype(np.float32), "notes": notes}

    def _preview(self, batch: Any) -> dict[str, Any]:
        """Team preview (SCORER.md 0.5): each position a pairing's first turn request, valued as a game's first
        decision, in chunks. Odds are not read (zeros)."""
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
        self._count(b, history if history is not None else self.decision.history, at)
        return values, odds, ours

    def _histories(self, b: Batch, x: Tensor) -> list[list[Tensor]]:
        """Each world's earlier requests' tokens, oldest first: the batch's history entries (SCORER.md section 7).
        x: every position's tokens [N, 8, d]."""
        return [list(x[self._index(b.entries(w))].unbind(0)) for w in range(len(b.worlds))]

    def _inputs(self, obs: dict[str, np.ndarray], keys: Sequence[str] = INPUTS) -> dict[str, Tensor]:
        """The arrays as tensors; a read-only array (the binding's views) is copied first."""
        out = {}
        for k in keys:
            a = np.ascontiguousarray(obs[k])
            out[k] = torch.from_numpy(a if a.flags.writeable else a.copy()).to(self.device)
        return out

    def _index(self, rows: np.ndarray) -> Tensor:
        return torch.as_tensor(rows, dtype=torch.long, device=self.device)

    def _count(self, b: Batch, history: dict[str, int], at: list[float]) -> None:
        """Record counts and timings; `at` holds the clock before embedding and after each stage. `leaves_no_choice`
        counts leaves at turns with no request of ours, a window training never made."""
        ms = [1000 * (t1 - t0) for t0, t1 in zip(at, at[1:], strict=False)]
        roots, entries = int(b.root.sum()), int(b.entry.sum())
        leaves = b.leaves()
        between = int(b.between.sum())
        counts = {"positions": roots + entries + between + int(leaves.sum()), "roots": roots,
                  "leaves": int(leaves.sum()), "between": between,
                  "leaves_after": int((leaves & (b.after > 0)).sum()), "history_entries": entries,
                  "leaves_no_choice": int((leaves & (b.kind == NO_CHOICE)).sum())}  # fmt: skip
        self.counts.update({"calls": 1, **counts})
        self.last = {**counts, "history": dict(history), "call_of_decision": b.call,
                     "embed_ms": ms[0], "history_ms": ms[1], "transformer_ms": ms[2]}  # fmt: skip

    # The network -------------------------------------------------------------------------------------------------
    def _root_sequences(self, b: Batch, x: Tensor, hist: list[list[Tensor]]) -> list[Tensor]:
        """Each world's sequence: its last `reach` earlier requests and its root [L, S, d]."""
        out = []
        for w, r in enumerate(b.roots().tolist()):
            h = min(len(hist[w]), self.reach)
            out.append(torch.cat([torch.stack(hist[w][len(hist[w]) - h :]), x[r][None]]) if h else x[r][None])
        return out

    def _evaluate(self, b: Batch, x: Tensor, moves: Tensor, seqs: list[Tensor],
                  owner: np.ndarray) -> tuple[np.ndarray, ...]:  # fmt: skip
        """Values [N], their odds [N, 14] and ours [N, 14]: each root and leaf read after its window (windows.py), a
        leaf after the sequence `owner` names (call 1: its world's; deeper: its parent's)."""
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
        theirs, mine = heads.both_odds(self.net, tokens, moves[at], arrays["rows"], arrays["mask"], prior)
        odds[read], ours[read] = theirs.cpu().numpy(), mine.cpu().numpy()
        return values, odds, ours

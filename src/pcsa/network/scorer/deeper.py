"""One decision's earlier calls, for a search deeper than one turn (Champions Gym's SCORER.md section 3).
At depth d lookahead makes up to d calls per decision; later calls name a `parent` in an earlier call and are not
sent its earlier positions again. So every position's tokens and its predecessor (`before`) are kept, plus each
world's root sequence, and a parent's window is rebuilt by following `before` back to a root.
Calls arrive in order from one thread (SCORER.md section 8): call 1 starts afresh, and a call that does not follow
on is refused, which fails its search (Champions Gym then answers with max damage).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from .batch import Batch


class Decision:
    """The decision under way: its positions' tokens and `before`, and its worlds' root sequences."""

    def __init__(self, window: int) -> None:
        self.window = window
        self.key: tuple[int, int] | None = None  # (battle_key, turn)
        self.call = 0
        self.tokens: list[Tensor] = []  # per call [N_c, S, d]
        self.before: list[np.ndarray] = []  # per call [N_c]
        self.roots: dict[int, Tensor] = {}  # a root's decision index -> its world's sequence [L, S, d], root last
        self.history: dict[str, int] = {}  # call 1's earlier requests per world, for the notes of later calls

    @property
    def count(self) -> int:
        return sum(len(b) for b in self.before)

    def first(self, b: Batch, x: Tensor, seqs: list[Tensor], history: dict[str, int]) -> None:
        """Call 1: the decision starts afresh. seqs: each world's sequence in world order."""
        self.key, self.call, self.history = (b.battle_key, b.turn), 1, history
        self.roots = {int(r): seqs[w] for w, r in enumerate(b.roots().tolist())}
        before = np.where(b.prev >= 0, b.prev, b.root_index)
        before[b.root | b.entry] = -1
        self.tokens, self.before = [x], [before]

    def follows(self, b: Batch) -> None:
        """ValueError unless `b` is the next call of the decision under way."""
        if self.key != (b.battle_key, b.turn) or b.call != self.call + 1 or b.offset != self.count:
            kept = f"call {self.call} of {self.key}, {self.count} positions"
            raise ValueError(f"scorer batch: call {b.call} (offset {b.offset}) of battle {b.battle_key} turn {b.turn}"
                             f" does not follow the calls kept ({kept})")  # fmt: skip

    def later(self, b: Batch, x: Tensor) -> None:
        """A call after the first, once its positions are scored: kept for the calls after it."""
        assert b.parent is not None
        self.call = b.call
        if not len(x):  # an empty call: nothing to keep
            return
        self.tokens.append(x)
        self.before.append(np.where(b.prev >= 0, b.offset + b.prev, b.parent))

    def sequences(self, parents: list[int]) -> list[Tensor]:
        """Each parent's sequence: the last `window` decisions of its window, the parent last."""
        tokens, before = torch.cat(self.tokens), np.concatenate(self.before)
        out = []
        for p in parents:
            back, at = [], p
            while len(back) < self.window and at not in self.roots:
                if at < 0:
                    raise ValueError(f"scorer batch: decision index {p} does not lead back to a root")
                back.append(at)
                at = int(before[at])
            mine = tokens[back[::-1]] if back else tokens[:0]
            if len(back) < self.window:
                mine = torch.cat([self.roots[at], mine])
            out.append(mine[-self.window :])
        return out

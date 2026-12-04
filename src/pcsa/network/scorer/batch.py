"""Reading the scorer's batch: the one place that knows its form.

Follows Champions Gym's contracts/SCORER.md sections 3 and 8: every field is read as an attribute or a mapping key;
the observation arrays under `obs` or on the batch itself; the positions' arrays on the batch, or under `positions`
as arrays or as one record per position. A batch without `history` has no history entries, one without `between` no
replace requests of ours inside lines, one without `prev` no between positions in any leaf's window, one without
`after` no leaves played on through replacements, one without `kind` no leaves where we have no choice.

SCORER.md 0.4 (Champions Gym 0.9.0.dev5) adds `call` and `offset` to the batch and `level` and `parent` to the
positions: a decision searched deeper than one turn makes one call per searched turn. A batch without `call` is of
0.3 (`call` 0 here) and is read as call 1. Calls 2 and up hold leaves and between positions only, each naming its
`parent`, a position of an earlier call of the decision by its decision index (`offset` + its row in its call).

A leaf's between positions (`chain`) are found by following `prev` from the leaf: our replace requests in its line
between the root and the leaf. Each must be a between position of the leaf's world placed before the position
naming it, as the batch's order has it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from torch import Tensor

from .contract import INPUTS


def _get(source: Any, name: str) -> Any:
    if source is None:
        return None
    if isinstance(source, Mapping):
        return source.get(name)
    return getattr(source, name, None)


def _position_array(batch: Any, name: str, required: bool = True) -> np.ndarray | None:
    value = _get(batch, name)
    positions = _get(batch, "positions")
    if value is None:
        value = _get(positions, name)
    if value is None and isinstance(positions, Sequence):
        value = [_get(p, name) for p in positions]
        value = None if any(v is None for v in value) else value
    if value is None and required:
        raise ValueError(f"scorer batch: no positions' {name}")
    return None if value is None else np.asarray(value)


def _ints(value: Any, n: int) -> np.ndarray:
    """An optional per-position array as int64, zeros when absent."""
    if value is None:
        return np.zeros(n, np.int64)
    return (value.cpu().numpy() if isinstance(value, Tensor) else np.asarray(value)).astype(np.int64)


@dataclass(frozen=True)
class Batch:
    """The fields of one call the scorer reads."""

    battle_key: int
    turn: int
    worlds: list[str]
    obs: dict[str, np.ndarray]  # INPUTS, leading N
    world: np.ndarray  # [N] index into worlds
    root: np.ndarray  # [N] bool
    root_index: np.ndarray  # [N] the row of the position's world's root
    entry: np.ndarray  # [N] bool: a history entry, an earlier request of the world
    between: np.ndarray  # [N] bool: our replace request inside a line (not read back)
    after: np.ndarray  # [N] replacement steps played on before a leaf
    kind: np.ndarray  # [N] the observation's request kind (3: a leaf where we have no choice)
    prev: np.ndarray  # [N] the last between position before a leaf or a between position in its line, -1 none
    call: int = 0  # the call of the decision, 1 first (SCORER.md 0.4); 0: a batch of 0.3, without the field
    offset: int = 0  # the positions of the decision's earlier calls
    level: np.ndarray | None = None  # [N] the searched turn of the position's line (0.4)
    parent: np.ndarray | None = None  # [N] the decision index of the position it was reached from, -1 in call 1

    @property
    def deeper(self) -> bool:
        """A call after the decision's first: no roots, no history entries."""
        return self.call > 1

    @classmethod
    def read(cls, batch: Any) -> Batch:
        source = _get(batch, "obs")
        source = batch if source is None else source
        obs = {}
        for k in INPUTS:
            v = _get(source, k)
            if v is None:
                raise ValueError(f"scorer batch: no {k} array")
            obs[k] = v.cpu().numpy() if isinstance(v, Tensor) else np.asarray(v)
        key, turn, worlds = (_get(batch, k) for k in ("battle_key", "turn", "worlds"))
        if key is None or turn is None or worlds is None:
            raise ValueError("scorer batch: battle_key, turn and worlds are needed")
        world, root, root_index = (_position_array(batch, k) for k in ("world", "root", "root_index"))
        assert world is not None and root is not None and root_index is not None
        entry = _position_array(batch, "history", required=False)
        entry = np.zeros(len(root), bool) if entry is None else entry.astype(bool)
        between = _position_array(batch, "between", required=False)
        between = np.zeros(len(root), bool) if between is None else between.astype(bool)
        after = _position_array(batch, "after", required=False)
        prev = _position_array(batch, "prev", required=False)
        prev = np.full(len(root), -1, np.int64) if prev is None else prev.astype(np.int64)
        kind, call, offset = _get(source, "kind"), _get(batch, "call"), _get(batch, "offset")
        level, parent = (_position_array(batch, k, required=False) for k in ("level", "parent"))
        n = len(root)
        b = cls(int(key), int(turn), [str(w) for w in worlds], obs, world.astype(np.int64), root.astype(bool),
                root_index.astype(np.int64), entry, between, _ints(after, n), _ints(kind, n), prev,
                0 if call is None else int(call), 0 if offset is None else int(offset),
                None if level is None else _ints(level, n), None if parent is None else _ints(parent, n))  # fmt: skip
        b.check()
        return b

    def check(self) -> None:
        n = len(self.obs["mask"])
        positions = (self.world, self.root, self.root_index, self.entry, self.between, self.after, self.kind)
        positions += (self.prev, *(a for a in (self.level, self.parent) if a is not None))
        if any(len(a) != n for a in (*self.obs.values(), *positions)):
            raise ValueError("scorer batch: the arrays and positions differ in length")
        if n and (self.world.min() < 0 or self.world.max() >= len(self.worlds)):
            raise ValueError("scorer batch: a position's world is outside the worlds")
        if self.deeper:
            self._check_deeper()
        else:
            self._check_first()
        named = np.flatnonzero((self.leaves() | self.between) & (self.prev >= 0))
        p = self.prev[named]
        earlier = (self.prev >= -1).all() and (p < named).all()
        if not earlier or not (self.between[p] & (self.world[p] == self.world[named])).all():
            raise ValueError("scorer batch: a prev is not an earlier between position of its world")

    def _check_first(self) -> None:
        n = len(self.root)
        if sorted(self.world[self.root].tolist()) != list(range(len(self.worlds))):
            raise ValueError("scorer batch: every world needs exactly one root")
        if (self.root & self.entry).any() or ((self.root | self.entry) & self.between).any():
            raise ValueError("scorer batch: a position is of one kind: root, history entry, between or leaf")
        ri = self.root_index
        if ((ri < 0) | (ri >= n)).any() or not (self.root[ri] & (self.world[ri] == self.world)).all():
            raise ValueError("scorer batch: a root_index is not its world's root")

    def _check_deeper(self) -> None:
        """Call 2 and up: leaves and between positions only, each with a parent among the earlier calls' positions."""
        if self.root.any() or self.entry.any():
            raise ValueError(f"scorer batch: call {self.call} has a root or a history entry")
        p = self.parent
        if p is None or (len(p) and ((p < 0) | (p >= self.offset)).any()):
            raise ValueError(f"scorer batch: call {self.call} needs each position's parent among the earlier calls")

    def roots(self) -> np.ndarray:
        """The row of each world's root, in world order."""
        rows = np.flatnonzero(self.root)
        return rows[np.argsort(self.world[rows], kind="stable")]

    def leaves(self) -> np.ndarray:
        return ~self.root & ~self.entry & ~self.between

    def chain(self, row: int) -> list[int]:
        """The between positions in the window of the leaf at `row`, oldest first (`prev` followed back)."""
        out = []
        at = int(self.prev[row])
        while at >= 0:
            out.append(at)
            at = int(self.prev[at])
        return out[::-1]

    def entries(self, w: int) -> np.ndarray:
        """The rows of world w's history entries, oldest first (their order in the batch)."""
        return np.flatnonzero(self.entry & (self.world == w))

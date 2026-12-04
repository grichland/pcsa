"""The scorer's own store of each world's earlier roots, used only with the scorer's `history` at 0, when Champions
Gym sends no history in the batch. It holds the roots the scorer was shown, so a request lookahead answered without
a search (a single legal action, the max damage fallback) is missing, and a redraw keeps tokens of the old builds.
"""

from __future__ import annotations

import re
from collections import Counter, OrderedDict
from dataclasses import dataclass, field

import numpy as np
from torch import Tensor

SAME_REQUEST = ("rows", "row_ids", "field", "last", "last_ids")  # a root asked again shows these unchanged
WORLD_ID = re.compile(r"^c(\d+)-d(\d+)(?:-r\d+)?$")
BATTLES = 256  # battles kept, the least recently used dropped: as many as play_games runs at once by default


def stable_id(world_id: str) -> tuple[str, str | None]:
    """(stable id, the three's digits) of a world id `c<three>-d<draw>-r<redraws>`: the id without its redraws. An id
    of another form is its own stable id, with no three."""
    m = WORLD_ID.match(world_id)
    if m is None:
        return world_id, None
    return f"c{m.group(1)}-d{m.group(2)}", m.group(1)


@dataclass
class Track:
    """One world's earlier roots: their encoded tokens [8, d], oldest first, and the newest root's request."""

    tokens: list[Tensor] = field(default_factory=list)
    turn: int | None = None
    arrays: dict[str, np.ndarray] | None = None

    def same_request(self, turn: int, arrays: dict[str, np.ndarray]) -> bool:
        return (self.tokens != [] and self.turn == turn and self.arrays is not None
                and all(np.array_equal(self.arrays[k], arrays[k]) for k in SAME_REQUEST))  # fmt: skip


class History:
    """Per battle and per stable world id, the tokens of the last `keep` roots. Each call takes every world's history
    and then adds the call's root to it:
      (a) a stable id seen before in the battle: its own (a redraw keeps it);
      (b) a stable id new in the battle: a copy of its three's d0 history, else of the kept world sharing the most
          preview indices with its three (the first on ties), else none;
      (c) stable ids of the battle missing from the call are dropped after it;
      (d) the same request asked again (same turn and root arrays as the newest root): the root replaces the newest
          entry instead of adding one;
      (e) `battles` battles are kept, the least recently used dropped."""

    def __init__(self, keep: int, battles: int = BATTLES) -> None:
        self.keep, self.battles = keep, battles
        self.store: OrderedDict[int, dict[str, Track]] = OrderedDict()
        self.counts: Counter = Counter()

    def _start(self, tracks: dict[str, Track], three: str | None) -> list[Tensor]:
        if three is None:
            return []
        d0 = tracks.get(f"c{three}-d0")
        if d0 is not None:
            self.counts["started_from_d0"] += 1
            return list(d0.tokens)
        best, shared = None, 0
        for sid, track in tracks.items():
            other = stable_id(sid)[1]
            n = len(set(three) & set(other)) if other is not None else 0
            if n > shared:
                best, shared = track, n
        self.counts["started_from_shared" if best is not None else "started_empty"] += 1
        return list(best.tokens) if best is not None else []

    def advance(self, key: int, turn: int, worlds: list[str], arrays: list[dict], tokens: Tensor) -> list[list]:
        """Each world's earlier roots for this call (oldest first); then its root (`arrays`, `tokens` [W, 8, d]) is
        kept."""
        tracks = self.store.pop(key, {})
        self.store[key] = tracks  # the most recently used last
        while len(self.store) > self.battles:
            self.store.popitem(last=False)
            self.counts["battles_dropped"] += 1
        taken, after = [], {}
        for w, world_id in enumerate(worlds):
            sid, three = stable_id(world_id)
            track = tracks.get(sid)
            if track is None:
                hist = self._start(tracks, three)
            elif track.same_request(turn, arrays[w]):
                hist = track.tokens[:-1]
                self.counts["asked_again"] += 1
            else:
                hist = list(track.tokens)
            taken.append(hist)
            after[sid] = Track((hist + [tokens[w]])[-self.keep :], turn, arrays[w])
        self.counts["dropped"] += len(set(tracks) - set(after))
        self.store[key] = after
        return taken

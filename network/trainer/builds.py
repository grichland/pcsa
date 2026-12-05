"""The heuristic build (stage 1 is skipped): a guess of the opponent's three brought Pokemon and their sets, from
what the battle has shown plus a table of common sets per species, written into CG's `opp_sets`.

CG offers no helper for this in Python: the pool table behind `sets=pool` and `lookahead@worlds` lives in Rust and
is not exposed, so the table here is counted from the same pool (make_build_table.py).

A guess is kept by preview slot, not by token row, so it can be written for any decision of the game: the rows
of an earlier decision are ordered as that decision saw them.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from pcsa.network.scorer.contract import OWN_ROWS, ROWS, Layout

TABLE = Path(__file__).resolve().parent / "data" / "build_table.json"
NEUTRAL = 23  # serious
NO_ITEM = 1


SEEN_TEAMS = TABLE.parent / "teams.json"  # the gym's pool and the teams pcsa met (make_seen_teams.py)


def stale(source: dict) -> None:
    """Refuses a table that was not counted from the installed gym's pool (or the seen-teams file made from it) and
    vocabulary."""
    import champions_gym as cg

    files = [Path(cg.TEAMS)] + ([SEEN_TEAMS] if SEEN_TEAMS.exists() else [])
    pools = {hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    if source.get("pool_sha256") not in pools or source.get("vocab") != dict(cg.VOCAB):
        raise RuntimeError(f"the build table is from CG {source.get('cg_version')}'s pool, not the installed {cg.__version__}'s: "
                           "run make_build_table.py")  # fmt: skip


class Build(NamedTuple):
    n: int
    moves: tuple[int, ...]
    item: int
    ability: int
    nature: int
    points: tuple[int, ...]
    stone: bool


class Set(NamedTuple):
    slot: int  # preview slot 0-5
    moves: tuple[int, ...]
    item: int  # 0 = not given
    ability: int
    nature: int
    points: tuple[int, ...]


Guess = tuple  # three Sets, by slot: what the memory of a game was computed with


class View(NamedTuple):
    """What a guess is made from and ordered by: the player's view of one decision (no N axis)."""

    species: np.ndarray  # [3] species id of their rows 3-5, 0 = not seen
    preview: np.ndarray  # [6]
    seen: np.ndarray  # [6]
    moves: np.ndarray  # [3, 4] revealed move ids
    item: np.ndarray  # [3] 0 unknown, 1 known to hold nothing
    ability: np.ndarray  # [3]
    mega: np.ndarray  # [3] bool
    gone: np.ndarray  # [3] bool: the item was used up or removed


def views(t, lay: Layout) -> list[View]:
    """The Views of a batch of player's-view arrays (champions_gym.Tensors with a leading N, or a dict)."""
    get = (lambda k: np.asarray(t[k])) if isinstance(t, dict) else (lambda k: np.asarray(getattr(t, k)))
    ids, rows = get("row_ids")[:, OWN_ROWS:ROWS], get("rows")[:, OWN_ROWS:ROWS]
    preview, seen = get("opp_preview"), get("opp_preview_seen")
    species, moves = ids[:, :, lay.id_species], ids[:, :, list(lay.id_moves)]
    item, ability = ids[:, :, lay.id_item], ids[:, :, lay.id_ability]
    mega, gone = rows[:, :, lay.is_mega] > 0, rows[:, :, lay.item_gone] > 0
    return [View(species[g], preview[g], seen[g], moves[g], item[g], ability[g], mega[g], gone[g]) for g in range(len(ids))]


class BuildTable:
    def __init__(self, path: Path | str = TABLE) -> None:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        stale(raw["source"])
        self.sets = {int(k): [Build(b["n"], tuple(b["moves"]), b["item"], b["ability"], b["nature"], tuple(b["points"]), b["stone"])
                              for b in v] for k, v in raw["species"].items()}  # fmt: skip
        self.mega_of = {int(k): int(v) for k, v in raw["mega_of"].items()}
        self.source = raw["source"]
        self._memo: dict = {}

    def base(self, species: int) -> int:
        return self.mega_of.get(species, species)

    def pick(self, species: int, moves: tuple = (), item: int = 0, ability: int = 0, mega: bool = False, gone: bool = False,
             taken: frozenset = frozenset()) -> tuple:  # fmt: skip
        """(moves, item, ability, nature, points) for a Pokemon: the most common set of the species that agrees with
        what it has shown. When none agrees with everything, the shown ability is dropped first, then the item, then
        the set holding most of the shown moves is taken; what was shown is then written over the set. `taken`:
        items their other Pokemon hold (Item Clause), avoided when a set allows it."""
        key = (species, moves, item, ability, mega, gone, taken)
        hit = self._memo.get(key)
        if hit is not None:
            return hit
        cands = self.sets.get(species, ())
        shown = set(moves)
        named = item > NO_ITEM and not gone  # a named item it still holds; after Mega Evolution, the stone
        has_moves = lambda b: shown <= set(b.moves)  # noqa: E731
        has_item = lambda b: (b.item == item if named else (b.stone if mega else True))  # noqa: E731
        has_ability = lambda b: mega or not ability or b.ability == ability  # noqa: E731  (a Mega shows the form's)
        free = lambda b: b.item not in taken  # noqa: E731
        best = None
        for tests in ((has_moves, has_item, has_ability, free), (has_moves, has_item, has_ability), (has_moves, has_item), (has_moves,)):
            ok = [b for b in cands if all(t(b) for t in tests)]
            if ok:
                best = ok[0]  # the table is sorted by count
                break
        if best is None and cands:
            best = max(cands, key=lambda b: (len(shown & set(b.moves)), b.n))
        # the item written: the one shown; nothing (0, not given) for one used up or removed, which CG fills itself
        own = item if (named or (item == NO_ITEM and not gone)) else 0
        if best is None:  # a species the pool lacks: only what was shown
            out = (tuple(moves) + (0,) * (4 - len(moves)), own, 0 if mega else ability, NEUTRAL, (0,) * 6)
        else:
            mv = list(best.moves)
            for m in moves:  # a shown move the set lacks takes the place of the set's last move not shown
                if m not in mv:
                    at = max((i for i in range(4) if mv[i] not in shown), default=None)
                    if at is not None:
                        mv[at] = m
            out = (
                tuple(mv),
                own if (own or gone) else best.item,
                best.ability if (mega or not ability) else ability,
                best.nature,
                best.points,
            )
        self._memo[key] = out
        return out

    def row_slots(self, v: View) -> tuple[dict[int, int], set[int]]:
        """(preview slot -> their row 0-2, the slots matched by species). A seen row whose species the preview
        lacks (Transform, Illusion) takes a seen slot no row matched, in order."""
        slot_of = {int(sp): i for i, sp in enumerate(v.preview)}
        rows: dict[int, int] = {}
        odd = []
        for r in range(3):
            sp = int(v.species[r])
            if sp:
                slot = slot_of.get(sp, slot_of.get(self.base(sp)))
                if slot is not None and slot not in rows:
                    rows[slot] = r
                else:
                    odd.append(r)
        exact = set(rows)
        for slot in np.flatnonzero(v.seen):
            if int(slot) not in rows and odd:
                rows[int(slot)] = odd.pop(0)
        return rows, exact

    def guess(self, v: View) -> Guess:
        """The three guessed brought, by preview slot. Seen ones keep their slot; the others are the first preview
        members not seen yet (a plain rule: nothing here predicts who was brought)."""
        rows, exact = self.row_slots(v)
        brought = sorted(set(rows) | {int(i) for i in np.flatnonzero(v.seen)})[:3]
        for slot in range(6):
            if len(brought) >= 3:
                break
            if slot not in brought and not v.seen[slot]:
                brought.append(slot)
        for slot in range(6):  # fewer than three left to choose from: fill up in preview order
            if len(brought) >= 3:
                break
            if slot not in brought:
                brought.append(slot)
        brought.sort()
        taken = frozenset(int(v.item[r]) for r in rows.values() if v.item[r] > NO_ITEM)
        out = []
        for slot in brought:
            sp = int(v.preview[slot])
            r = rows.get(slot)
            if r is None or slot not in exact:  # not seen, or seen as another species: the species' common set
                s = self.pick(sp, taken=taken)
            else:
                shown = tuple(int(m) for m in v.moves[r] if m)
                own = int(v.item[r])
                s = self.pick(sp, shown, own, int(v.ability[r]), bool(v.mega[r]), bool(v.gone[r]), taken - {own})
            out.append(Set(slot, *s))
            if s[1] > NO_ITEM:
                taken = taken | {s[1]}
        return tuple(out)

    def order(self, guess: Guess, v: View) -> list[Set | None]:
        """The guess's Sets in the order of a decision's rows 3-5: a seen row takes its own slot's Set, the rows not
        seen take the remaining Sets in preview order. None where the guess has nothing for a seen row."""
        by_slot = {s.slot: s for s in guess}
        out: list[Set | None] = [None, None, None]
        used = set()
        for slot, r in self.row_slots(v)[0].items():
            if slot in by_slot:
                out[r] = by_slot[slot]
                used.add(slot)
        rest = [s for s in guess if s.slot not in used]
        for r in range(3):
            if not int(v.species[r]) and rest:
                out[r] = rest.pop(0)
        return out

    def opp_sets(self, guesses: list[Guess | None], vs: list[View]):
        """champions_gym.OppSets [N, ...] of the guesses, each ordered for its View; None leaves the player's view."""
        import champions_gym as cg

        n = len(guesses)
        o = cg.new_opp_sets(n)
        slot, moves, item, ability, nature, points = (np.asarray(a) for a in o)
        for g in range(n):
            if guesses[g] is None:
                continue
            for r, s in enumerate(self.order(guesses[g], vs[g])):
                if s is None:
                    continue
                slot[g, r], item[g, r], ability[g, r], nature[g, r] = s.slot, s.item, s.ability, s.nature
                moves[g, r], points[g, r] = s.moves, s.points
        return cg.OppSets(slot, moves, item, ability, nature, points)

    def one(self, guess: Guess, v: View):
        """One game's OppSets (no N axis), for champions_gym.tensors(battle, opp_sets=...)."""
        import champions_gym as cg

        return cg.OppSets(*(np.ascontiguousarray(a[0]) for a in self.opp_sets([guess], [v])))

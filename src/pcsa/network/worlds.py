"""The search's guesses of the opponent's hidden team ("worlds"): what the Battle showed is kept, the rest is drawn
from the belief head's outputs inside the species' learnset, with the commonest known set of the species for
nature and stat points. Each guess becomes an engine Game (Champions Gym 0.5.0 or later); a guess the Game still
changes after one repair is dropped.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from pcsa.common.paths import assets_dir

from . import layout as L
from . import vocab

TOP = 3  # items and abilities are drawn from the belief head's likeliest few
BROUGHT, MOVES_FIELD = "brought", "moves"


class NoSearch(Exception):
    """Search cannot answer this request; the message says why."""


def to_id(text: str) -> str:
    return "".join(c for c in str(text).lower() if c.isalnum())


def common_sets(builds: dict | None) -> dict[str, dict]:
    """species id -> the commonest set of a top-builds file (ids): moves, item, ability, nature, points."""
    out: dict[str, dict] = {}
    for name, entry in ((builds or {}).get("species") or {}).items():
        sets = entry.get("builds") or []
        if sets:
            s = sets[0]
            out[to_id(name)] = {
                "moves": [to_id(m) for m in s.get("moves") or []],
                "item": to_id(s.get("item") or ""),
                "ability": to_id(s.get("ability") or ""),
                "nature": to_id(s.get("nature") or ""),
                "points": dict(s.get("points") or {}),
            }
    return out


@dataclass
class Rates:
    """Their bring and lead rates per species from recorded live previews (assets/sets/opponent_preview_rates.json):
    a species is looked up by its form, then its base species, else the table's default. `mega_picks`: how much
    likelier three with 0, 1, or 2 and more usual Mega stone holders are than the bring rates alone say."""

    species: dict[str, dict]
    default: dict
    base: dict[str, str]
    mega_picks: dict[int, float] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str) -> Rates:
        table = json.loads(Path(path).read_text(encoding="utf-8"))
        dex = json.loads((assets_dir() / "game" / "cg" / "species.json").read_text(encoding="utf-8"))["species"]
        base = {sid: to_id(s.get("baseSpecies") or sid) for sid, s in dex.items()}
        mega = {int(k): float(v) for k, v in (table.get("mega_picks") or {}).items()}
        return cls(table.get("species") or {}, table.get("default") or {"brought_rate": 0.5}, base, mega)

    def _of(self, species: str | None) -> dict:
        return self.species.get(species or "") or self.species.get(self.base.get(species or "", "")) or self.default

    def brought(self, species: str | None) -> float:
        return float(self._of(species).get("brought_rate", 0.5))

    def lead(self, species: str | None) -> float:
        return float(self._of(species).get("lead_rate", 1 / 6))

    def holder(self, species: str | None) -> bool:
        """Whether the species usually holds a Mega stone."""
        return bool(self._of(species).get("mega_holder"))

    def trio_weight(self, species: Sequence[str | None], trio: Sequence[int],
                    known: dict[int, bool] | None = None) -> float:  # fmt: skip
        """How likely they bring exactly `trio` (preview slots): the bring rates of the three in and the others
        out, times the Mega factor of the holders among the three (`known`: slots the battle has settled)."""
        b = np.clip([self.brought(s) for s in species], 0.01, 0.99)
        inside = np.isin(np.arange(len(b)), list(trio))
        holders = sum((known or {}).get(i, self.holder(species[i])) for i in trio)
        return float(np.where(inside, b, 1 - b).prod()) * self.mega_picks.get(min(int(holders), 2), 1.0)

    def pick_weights(self, species: Sequence[str | None], power: float) -> np.ndarray:
        """How likely each of their preview picks is, [PREVIEW_ACTIONS] summing to 1: the three's weight times the
        lead's share of the three's lead rates, raised to `power` (0: all equal)."""
        lead = np.maximum([self.lead(s) for s in species], 1e-3)
        w = np.empty(L.PREVIEW_ACTIONS)
        for a, trio in enumerate(L.preview_combos()):
            w[a] = self.trio_weight(species, trio) * lead[trio[0]] / lead[list(trio)].sum()
        w = w**power
        return w / w.sum()

    def draw_rest(self, species: Sequence[str | None], seen: Sequence[int], hidden: Sequence[int], need: int,
                  rng: np.random.Generator, known: dict[int, bool] | None = None) -> list[int]:  # fmt: skip
        """`need` of the `hidden` preview slots to go with the ones `seen`, drawn by the weight of the whole three."""
        combos = list(itertools.combinations(hidden, need))
        w = np.array([self.trio_weight(species, [*seen, *c], known) for c in combos])
        return list(combos[int(rng.choice(len(combos), p=w / w.sum()))])


@dataclass
class Belief:
    """The belief head's outputs for one decision, per observation row 6-11: probabilities and the row's species."""

    species: list[str | None]
    brought: np.ndarray  # [6]
    moves: np.ndarray  # [6, moves]
    item: np.ndarray  # [6, items]
    ability: np.ndarray  # [6, abilities]
    rates: Rates | None = None  # with them, their unseen members are drawn by the weight of the whole three

    def row(self, names: Sequence[str | None]) -> int | None:
        wanted = [n for n in names if n]
        for j, s in enumerate(self.species):
            if s and s in wanted:
                return j
        for j, s in enumerate(self.species):
            if s and any(s.startswith(n) or n.startswith(s) for n in wanted):
                return j
        return None


@dataclass
class Tables:
    """Vocabulary look-ups and the learnset, shared by every decision."""

    learnset: np.ndarray  # bool [species, moves]
    sets: dict[str, dict]
    species_id: dict[str, int] = field(default_factory=dict)
    move_id: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        t = vocab.tables()
        self.species_id = {n: i for i, n in enumerate(t["species"]) if n}
        self.move_id = {n: i for i, n in enumerate(t["moves"]) if n}
        self.moves, self.items, self.abilities = t["moves"], t["items"], t["abilities"]

    def learnable(self, names: Sequence[str | None]) -> np.ndarray | None:
        for n in names:
            i = self.species_id.get(n or "")
            if i is not None and i < len(self.learnset) and self.learnset[i].any():
                return self.learnset[i]
        return None


def _draw(rng: np.random.Generator, p: np.ndarray, k: int) -> list[int]:
    """Up to k different indices drawn in proportion to p."""
    p = np.clip(np.asarray(p, np.float64), 0.0, None)
    live = int((p > 0).sum())
    if k <= 0 or live == 0:
        return []
    return [int(i) for i in rng.choice(len(p), size=min(k, live), replace=False, p=p / p.sum())]


def _top(p: np.ndarray, k: int) -> np.ndarray:
    """p with all but its k largest entries (and id 0, unknown) at zero."""
    q = np.array(p, np.float64)
    q[0] = 0.0
    if len(q) > k:
        q[np.argsort(q)[:-k]] = 0.0
    return q


def guess_set(p: Any, slot: int, species: str, belief: Belief, tables: Tables, rng: np.random.Generator) -> dict:
    """One opposing Pokémon's set: what the Battle showed, the rest drawn from the belief head inside the learnset;
    nature and stat points (and anything the belief cannot give) from the species' commonest set."""
    names = [p.form, p.species, species]
    row = belief.row(names)
    common = next((tables.sets[n] for n in names if n and n in tables.sets), {})
    known = [str(m) for m, _ in (p.moves or ())][: L.MOVE_SLOTS]
    need = L.MOVE_SLOTS - len(known)
    can = tables.learnable(names)
    moves = list(known)
    if need > 0 and row is not None and can is not None:
        prob = np.where(can[: belief.moves.shape[1]], belief.moves[row][: len(can)], 0.0)
        prob[0] = 0.0
        for m in known:
            if m in tables.move_id and tables.move_id[m] < len(prob):
                prob[tables.move_id[m]] = 0.0
        moves += [tables.moves[i] for i in _draw(rng, prob, need)]  # type: ignore[misc]
    ids = tables.move_id
    fits = [m for m in common.get("moves", []) if can is None or (m in ids and ids[m] < len(can) and can[ids[m]])]
    moves += [m for m in fits if m not in moves][: L.MOVE_SLOTS - len(moves)]
    out: dict[str, Any] = {"slot": slot, "moves": moves}
    if p.item is None:
        drawn = _draw(rng, _top(belief.item[row], TOP), 1) if row is not None else []
        out["item"] = (tables.items[drawn[0]] or "") if drawn else common.get("item", "")
    if p.ability is None:
        drawn = _draw(rng, _top(belief.ability[row], TOP), 1) if row is not None else []
        ability = tables.abilities[drawn[0]] if drawn else common.get("ability")
        if ability:
            out["ability"] = ability
    if common.get("nature"):
        out["nature"] = common["nature"]
    if common.get("points"):
        out["points"] = common["points"]
    return out


def _holders(team: Sequence[Any], seen: Sequence[int]) -> dict[int, bool]:
    """The seen slots whose Mega stone the battle has settled: Mega Evolved or a stone shown, or another item."""
    stones, out = set(vocab.mega_stones()), {}
    for i in seen:
        item = getattr(team[i], "item", None)
        if "mega" in to_id(getattr(team[i], "form", "") or "") or (item and to_id(item) in stones):
            out[i] = True
        elif item is not None:
            out[i] = False
    return out


def pick_three(battle: Any, belief: Belief, rng: np.random.Generator, lead: str | None) -> list[int]:
    """Their three by preview slot, lead first: the ones seen, the rest drawn by the belief's `brought`."""
    preview = [str(s) for s in battle.opponent_preview]
    team = list(battle.opponent_team)
    seen = [i for i, p in enumerate(team) if p.revealed][: L.OWN_PICKS]
    hidden = [i for i, p in enumerate(team) if not p.revealed and i < len(preview)]
    if len(seen) < L.OWN_PICKS <= len(seen) + len(hidden) and belief.rates is not None:
        seen = seen + belief.rates.draw_rest(preview, seen, hidden, L.OWN_PICKS - len(seen), rng,
                                             _holders(team, seen))  # fmt: skip
    elif len(seen) < L.OWN_PICKS and hidden:
        weight = []
        for i in hidden:
            row = belief.row([preview[i]])
            weight.append(float(belief.brought[row]) if row is not None else 0.5)
        picked = _draw(rng, np.maximum(np.array(weight), 1e-6), L.OWN_PICKS - len(seen))
        seen = seen + [hidden[k] for k in picked]
    if len(seen) != L.OWN_PICKS:
        raise NoSearch(f"only {len(seen)} of their three can be named")

    def first(i: int) -> tuple:
        p = team[i]
        led = lead is not None and lead in (p.species, p.form, preview[i])
        return (not led, not p.active, not p.revealed)

    return sorted(seen, key=first)


def guess_team(
    battle: Any, belief: Belief, tables: Tables, rng: np.random.Generator, lead: str | None
) -> tuple[list[dict], list[str]]:
    """A guess at their three, lead first: (the sets for Session.game, each one's species), each set drawn part
    by part (worlds_mode legacy)."""
    preview, team = [str(s) for s in battle.opponent_preview], list(battle.opponent_team)
    order = pick_three(battle, belief, rng, lead)
    return [guess_set(team[i], i, preview[i], belief, tables, rng) for i in order], [preview[i] for i in order]


def repair(guess: list[dict], species: list[str], rejected: Sequence, shown: dict[int, set] | None = None) -> None:
    """Take out of the guess what the Game refused, so the guess is the set the Game then holds. A move the
    Battle showed (`shown`, by preview slot) is never taken out: a Game that refuses one is not this battle."""
    for name, part, reason in rejected:
        at = [k for k, s in enumerate(species) if s == name or s.startswith(str(name)) or str(name).startswith(s)]
        if not at or part == BROUGHT:
            continue
        g = guess[at[0]]
        if part == MOVES_FIELD:
            words = set(str(reason).replace(";", " ").replace(",", " ").split())
            keep = (shown or {}).get(g["slot"], set())
            g["moves"] = [m for m in g["moves"] if m not in words or m in keep]
        else:
            g.pop(part, None)


@dataclass
class World:
    guess: list[dict]
    species: list[str]  # by the Game's team slot
    game: Any
    root: Any = None
    sims: int = 0
    notes: list[dict] = field(default_factory=list)  # per Pokémon, with worlds_mode builds
    repaired: bool = False

    def moves(self, slot: int) -> list[str]:
        return self.guess[slot]["moves"] if 0 <= slot < len(self.guess) else []


def build_worlds(battle: Any, belief: Belief, tables: Tables, make: Callable, count: int,  # noqa: PLR0913
                 rng: np.random.Generator, lead: str | None, draw: Callable | None = None,
                 ) -> tuple[list[World], list[str]]:  # fmt: skip
    """Up to `count` different guesses as Games. A guess the Game changes (a set part refused) is repaired and
    tried once more, and dropped if the Game still changes it. `draw(battle, order, rng) -> (sets, notes)` draws
    the sets of their three (preview slots, lead first) in place of guess_set (worlds_mode builds)."""
    worlds, dropped, seen = [], [], set()
    for _ in range(count):
        notes: list[dict] = []
        if draw is None:
            guess, species = guess_team(battle, belief, tables, rng, lead)
        else:
            order = pick_three(battle, belief, rng, lead)
            guess, notes = draw(battle, order, rng)
            species = [str(battle.opponent_preview[i]) for i in order]
        key = json.dumps(guess, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        repaired = False
        try:
            game, rejected = make(battle, guess, int(rng.integers(1 << 62)))
            if any(r[1] != BROUGHT for r in rejected):  # once more without the parts the Game refused
                repaired = True
                team = list(battle.opponent_team)
                shown = {g["slot"]: {str(m) for m, _ in team[g["slot"]].moves or ()} for g in guess}
                repair(guess, species, rejected, shown)
                game, rejected = make(battle, guess, int(rng.integers(1 << 62)))
        except Exception as error:
            dropped.append(f"{type(error).__name__}: {error}")
            continue
        changed = [r for r in rejected if r[1] != BROUGHT]
        if changed:
            dropped.append("; ".join(f"{r[0]} {r[1]}: {r[2]}" for r in changed))
            continue
        for r in rejected:  # the one that led is moved first in the State
            at = [k for k, s in enumerate(species) if s == r[0] or s.startswith(r[0]) or str(r[0]).startswith(s)]
            if at:
                guess.insert(0, guess.pop(at[0]))
                species.insert(0, species.pop(at[0]))
                if len(notes) == len(species):
                    notes.insert(0, notes.pop(at[0]))
        worlds.append(World(guess, species, game, notes=notes, repaired=repaired))
    return worlds, dropped

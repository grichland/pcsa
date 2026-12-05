"""Turn-order and damage evidence of one battle for the builds sweep's cards (tools/builds_cards.py).

Not run on its own. CardTracker is pcsa.network.evidence.Tracker (items seen, forms, stages, paralysis,
Tailwind, Trick Room) that also keeps, for every turn both sides moved, a turn-order fact with the reasons it
may not reflect speed (caveats), and for each of our attacks the HP% it took from theirs. speed_bounds turns
the usable facts of one opposing Pokémon into the speed stat range its build can have.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from pcsa.network.builds import Dex
from pcsa.network.evidence import ORDER_ABILITIES, ORDER_ITEMS, SPEED_ITEMS, Tracker, effective, to_id

MAX_POINTS = 32
SCREENS = ("reflect", "lightscreen", "auroraveil")
STAT_MOVES = {"bodypress": "def"}  # attacks that use another of our stats
NOT_OURS = {"foulplay"}  # attacks that use their stat, not ours
# caveats after which a turn's order says nothing of speed
BLOCKING = ("trick room", "called move", "priority", "order effect", "our speed unknown")


@dataclass
class CardTracker(Tracker):
    """Tracker plus every turn's order fact and our attacks' damage."""

    moves: dict[str, dict] = field(default_factory=dict)  # CG's moves table (category)
    facts: list[dict] = field(default_factory=list)
    damage: list[dict] = field(default_factory=list)
    turn_no: int = 0
    screens: set[str] = field(default_factory=set)
    own_boost: dict[str, int] = field(default_factory=dict)
    hit: dict | None = None  # our attack the next HP loss of theirs belongs to
    snap: dict[str, dict] = field(default_factory=dict)  # per side, the speed state at its first move this turn

    def feed(self, events: Sequence[dict]) -> None:
        for e in events:
            if not isinstance(e, dict):
                continue
            if e.get("k") == "turn":
                self._close_turn()
                self.turn_no = int(e.get("n") or self.turn_no + 1)
                continue
            self._watch(e)
            if e.get("k") == "move" and e.get("side") in ("own", "opp") and e["side"] not in self.snap:
                self.snap[e["side"]] = self._snapshot(e)
            self.turn.append(e)
            self._state(e)

    def finish(self) -> None:
        """Close the last turn (no turn row follows it)."""
        self._close_turn()

    def _close_turn(self) -> None:
        fact = order_fact(self, self.turn)
        if fact is not None:
            self.facts.append(fact)
        self.snap = {}
        super()._close_turn()

    def _snapshot(self, e: dict) -> dict:
        """The speed state as this side's first move of the turn starts (before what the move itself changes)."""
        mon = to_id(e.get("mon"))
        if e.get("side") == "own":
            return {"mon": mon, "speed": self._our_speed(mon), "trick_room": self.trick_room}
        return {
            "mon": mon,
            "form": self.form.get(("opp", mon), mon),
            "stage": self.stage.get("opp", 0),
            "par": ("opp", mon) in self.par,
            "tailwind": "opp" in self.tailwind,
            "trick_room": self.trick_room,
        }

    def _watch(self, e: dict) -> None:
        k, side = e.get("k"), e.get("side")
        if k == "side" and side == "opp" and to_id(e.get("effect")) in SCREENS:
            (self.screens.add if e.get("what") == "start" else self.screens.discard)(to_id(e.get("effect")))
        elif k == "enter" and side == "own":
            self.own_boost = {}
        elif k == "boost" and side == "own":
            for s in e.get("stats") or []:
                self.own_boost[s] = max(-6, min(6, self.own_boost.get(s, 0) + int(e.get("by") or 0)))
        if k == "move":
            self.hit = self._attack(e) if side == "own" and not e.get("called_by") else None
        elif k in ("crit", "result", "hits") and self.hit is not None:
            self.hit[k] = e.get("how") or e.get("n") or True
        elif k == "hp" and side == "opp" and e.get("dir") == "lost" and self.hit is not None:
            self.damage.append({**self.hit, "their_mon": to_id(e.get("mon")), "before_pct": e.get("before_pct"),
                                "after_pct": e.get("after_pct"), "screens": sorted(self.screens)})  # fmt: skip
            self.hit = None
        elif k not in ("crit", "result", "hits", "hp"):
            self.hit = None

    def _attack(self, e: dict) -> dict | None:
        move = to_id(e.get("move"))
        category = (self.moves.get(move) or {}).get("category")
        if category not in ("physical", "special") or move in NOT_OURS:
            return None
        mon = to_id(e.get("mon"))
        stat = STAT_MOVES.get(move, "atk" if category == "physical" else "spa")
        own = next((s for s in self.own if to_id(s.get("species")) == mon), {})
        value = (own.get("stats") or {}).get(stat)
        form = self.form.get(("own", mon))
        return {"turn": self.turn_no, "our_mon": mon, "move": move, "stat": stat, "our_stat": value,
                "our_stage": self.own_boost.get(stat, 0), "our_form": form}  # fmt: skip


def order_fact(tr: CardTracker, events: list[dict]) -> dict | None:
    """The turn's order of the two first moves, with what may make it say nothing of speed (the speed state
    as each side's first move started)."""
    first: dict[str, dict] = {}
    for e in events:
        if e.get("k") == "move" and e.get("side") in ("own", "opp") and e["side"] not in first:
            first[e["side"]] = e
    if len(first) < 2 or len(tr.snap) < 2:
        return None
    order = [e.get("side") for e in events if e.get("k") == "move" and e is first.get(e.get("side"))]
    own, opp = tr.snap["own"], tr.snap["opp"]
    caveats = []
    if own["trick_room"] or opp["trick_room"]:
        caveats.append("trick room")
    if any(first[s].get("called_by") for s in first):
        caveats.append("called move")
    prio = {s: int(first[s].get("priority", tr.dex.priority.get(to_id(first[s].get("move")), 0))) for s in first}
    if prio["own"] != prio["opp"]:
        caveats.append(f"priority: theirs {prio['opp']}, ours {prio['own']}")
    caveats += [f"order effect: {to_id(e.get('item') or e.get('ability'))}" for e in events if _order_event(e)]
    if own["speed"] is None:
        caveats.append("our speed unknown (or our ability or item changes order)")
    caveats += [c for c, on in ((f"their speed stage {opp['stage']:+d}", opp["stage"]),
                                ("they are paralysed", opp["par"]), ("their tailwind", opp["tailwind"])) if on]  # fmt: skip
    return {"turn": tr.turn_no, "our_mon": own["mon"], "our_speed": own["speed"], "their_mon": opp["mon"],
            "their_form": opp["form"], "they_moved_first": order[0] == "opp", "their_stage": opp["stage"],
            "their_par": opp["par"], "their_tailwind": opp["tailwind"], "caveats": caveats,
            "usable": not any(c.startswith(BLOCKING) for c in caveats)}  # fmt: skip


def _order_event(e: dict) -> bool:
    if e.get("k") not in ("item", "ability"):
        return False
    return to_id(e.get("item")) in ORDER_ITEMS or to_id(e.get("ability")) in ORDER_ABILITIES


def nature_classes(dex: Dex) -> dict[str, str]:
    """One nature id per speed class: raising Speed, neutral, lowering it."""
    ids = sorted(dex.natures)
    return {"+spe": next(n for n in ids if dex.natures[n][0] == "spe"),
            "neutral": next(n for n in ids if dex.natures[n][0] is None),
            "-spe": next(n for n in ids if dex.natures[n][1] == "spe")}  # fmt: skip


def _fits(f: dict, dex: Dex, species: str, nature: str, points: int, item: str) -> bool:
    spread = (0, 0, 0, 0, 0, points)
    raw = dex.speed(f["their_form"], nature, spread) or dex.speed(species, nature, spread)
    if raw is None:
        return True
    theirs = effective(raw, f["their_stage"], item, f["their_par"], f["their_tailwind"])
    return theirs >= f["our_speed"] if f["they_moved_first"] else theirs <= f["our_speed"]


def speed_bounds(facts: list[dict], dex: Dex, species: str, item: str | None, ability: str | None) -> dict:
    """The speed stat (level 50, no stage or item) their `species` can have by the usable facts, and the Speed
    points each nature class allows. A speed tie may go either way. An unseen item is taken as no speed item."""
    use = [f for f in facts if f["usable"]]
    out: dict = {"facts_used": len(use), "min_speed": None, "max_speed": None, "points_by_nature": None,
                 "assumes": None}  # fmt: skip
    if not use:
        return out
    if ability and to_id(ability) in ORDER_ABILITIES:
        return {**out, "assumes": f"none: their ability {ability} changes order"}
    held = to_id(item) if item else ""
    out["assumes"] = (f"item {item}" if item else "no Choice Scarf or Iron Ball (item not seen)") + (
        "" if ability else "; ability not seen (Chlorophyll, Swift Swim and the like would change order)"
    )
    by_class, speeds = {}, []
    for cls, nature in nature_classes(dex).items():
        ok = [p for p in range(MAX_POINTS + 1) if all(_fits(f, dex, species, nature, p, held) for f in use)]
        by_class[cls] = [ok[0], ok[-1]] if ok else None
        speeds += [s for p in ok if (s := dex.speed(species, nature, (0, 0, 0, 0, 0, p))) is not None]
    out["points_by_nature"] = by_class
    out["contradiction"] = not speeds
    if speeds and any(f["they_moved_first"] for f in use):
        out["min_speed"] = min(speeds)
    if speeds and any(not f["they_moved_first"] for f in use):
        out["max_speed"] = max(speeds)
    if held in SPEED_ITEMS:
        out["assumes"] += f" (x{SPEED_ITEMS[held]})"
    return out

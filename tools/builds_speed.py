"""Turn-order and damage evidence of one battle for the builds sweep's cards (tools/builds_cards.py).

Not run on its own. CardTracker is pcsa.network.evidence.Tracker plus a turn-order fact per turn both sides moved
(with caveats that make it unusable: Trick Room, priority, order items and abilities, hidden Prankster or Unburden, a
missed Speed boost, Illusion ...) and the HP% each of our attacks took. speed_bounds turns the usable facts of one
opposing Pokémon into its speed range; a Mega's facts use the Mega form's base Speed."""

from __future__ import annotations

import functools
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from builds_events import item_how

from pcsa.common.paths import assets_dir
from pcsa.network.builds import Dex
from pcsa.network.evidence import ORDER_ABILITIES, ORDER_ITEMS, SPEED_ITEMS, Tracker, effective, to_id

MAX_POINTS = 32
SCREENS = ("reflect", "lightscreen", "auroraveil")
STAT_MOVES = {"bodypress": "def"}  # attacks that use another of our stats
NOT_OURS = {"foulplay"}  # attacks that use their stat, not ours
# caveats after which a turn's order says nothing of speed
BLOCKING = ("trick room", "called move", "priority", "order effect", "our speed unknown", "possible priority",
            "illusion", "speed boost not seen", "possible unburden")  # fmt: skip
# abilities that give a move priority without showing, by the moves they apply to
PRIORITY_ABILITIES: dict[str, Callable[[dict], bool]] = {
    "prankster": lambda m: m.get("category") == "status",
    "galewings": lambda m: m.get("type") == "flying",
    "triage": lambda m: "heal" in (m.get("flags") or []),
}
SPEED_ABILITIES = ("unburden",)  # double Speed once the item is gone, without showing
TERRAIN_PRIORITY = {"grassyglide": "grassyterrain"}  # +1 priority in that terrain
# moves that raise the user's Speed (Flame Charge and the like only when they hit)
SPEED_UP = frozenset({"shellsmash", "dragondance", "quiverdance", "agility", "rockpolish", "autotomize", "flamecharge",
                      "trailblaze", "rapidspin", "shiftgear", "clangoroussoul", "noretreat", "victorydance", "tidyup",
                      "aquastep", "esperwing", "nitrocharge", "geargrind"})  # fmt: skip
NO_BOOST = ("fail", "miss", "protect")  # rows after a Speed-raising move that explain its missing boost


@functools.cache
def game_table(name: str) -> dict:
    """CG's table assets/game/cg/<name>.json."""
    return json.loads((assets_dir() / "game" / "cg" / f"{name}.json").read_text(encoding="utf-8"))[name]


def legal_abilities(sid: str) -> set[str]:
    return {to_id(a) for a in ((game_table("species").get(sid) or {}).get("abilities") or {}).values()}


@dataclass
class CardTracker(Tracker):
    """Tracker plus every turn's order fact and our attacks' damage."""

    moves: dict[str, dict] = field(default_factory=lambda: game_table("moves"))  # CG's moves table
    facts: list[dict] = field(default_factory=list)
    damage: list[dict] = field(default_factory=list)
    turn_no: int = 0
    screens: set[str] = field(default_factory=set)
    own_boost: dict[str, int] = field(default_factory=dict)
    hit: dict | None = None  # our attack the next HP loss of theirs belongs to
    snap: dict[str, dict] = field(default_factory=dict)  # per side, the speed state its first move's order had
    # stages, paralysis and tailwind as the turn's first move started: what decided the turn's order
    decided: tuple[dict, set, set] | None = None
    passing: set[str] = field(default_factory=set)  # sides whose Pokémon used Baton Pass this turn: its stages go on
    terrain: str = ""
    shown_ability: dict[str, str] = field(default_factory=dict)  # their mon -> the ability it showed last
    boosting: tuple[str, str, int] | None = None  # their (mon, Speed-raising move, turn) awaiting its boost row
    unseen_boost: dict[str, str] = field(default_factory=dict)  # their mon -> the boost the events missed
    item_lost: dict[str, str] = field(default_factory=dict)  # their mon -> the item it lost in this stay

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
                if not self.snap:
                    self.decided = (dict(self.stage), set(self.par), set(self.tailwind))
                self.snap[e["side"]] = self._snapshot(e)
            self.turn.append(e)
            self._state(e)

    def finish(self) -> None:
        """Close the last turn (no turn row follows it)."""
        self._close_turn()

    def _close_turn(self) -> None:
        self._settle_boost()
        fact = order_fact(self, self.turn)
        if fact is not None:
            self.facts.append(fact)
        self.snap, self.decided = {}, None
        self.passing.clear()
        super()._close_turn()

    def _state(self, e: dict) -> None:
        """Tracker's, but the Pokémon that comes in on a Baton Pass keeps the Speed stage passed to it (18 Dec 2026:
        eleven receivers of +1 to +6 were read at +0, and their bounds were void)."""
        k, side = e.get("k"), e.get("side")
        if k == "move" and side in ("own", "opp") and to_id(e.get("move")) == "batonpass" and not e.get("called_by"):
            self.passing.add(str(side))
        elif k == "fail" and side in self.passing:
            self.passing.discard(str(side))
        if k == "enter" and side in self.passing:
            kept = self.stage.get(str(side), 0)
            super()._state(e)
            self.stage[str(side)] = kept
            self.passing.discard(str(side))
            return
        super()._state(e)

    def _snapshot(self, e: dict) -> dict:
        """The speed state of this side's first move of the turn: stages, paralysis and tailwind as the turn's
        FIRST move started, which is what decided the order. What that first move changed for the side moving
        second (Weak Armor's +2 after our hit, a paralysis) came after it (18 Dec 2026: three Ceruledge)."""
        now = self.stage, self.par, self.tailwind
        if self.decided is not None:
            self.stage, self.par, self.tailwind = self.decided
        try:
            return self._snapshot_now(e)
        finally:
            self.stage, self.par, self.tailwind = now

    def _snapshot_now(self, e: dict) -> dict:
        mon = to_id(e.get("mon"))
        if e.get("side") == "own":
            return {"mon": mon, "speed": self._our_speed(mon), "trick_room": self.trick_room, "terrain": self.terrain}
        return {
            "mon": mon,
            "form": self.form.get(("opp", mon), mon),
            "stage": self.stage.get("opp", 0),
            "par": ("opp", mon) in self.par,
            "tailwind": "opp" in self.tailwind,
            "trick_room": self.trick_room,
            "terrain": self.terrain,
            "unseen_boost": self.unseen_boost.get(mon),
            "item_lost": self.item_lost.get(mon),
        }

    def _speed_state(self, e: dict, k: object, side: object, mon: str) -> None:
        """Tracker's, but a boost_reset keeps the stages it does not touch (White Herb only the lowered ones)."""
        if k != "boost_reset":
            super()._speed_state(e, k, side, mon)
            return
        what, stage = e.get("what"), self.stage
        if what == "swap" and (not e.get("stats") or "spe" in e["stats"]):
            stage["own"], stage["opp"] = stage.get("opp", 0), stage.get("own", 0)
        for s in [str(side)] if side in ("own", "opp") else ["own", "opp"]:
            now, other = stage.get(s, 0), stage.get("opp" if s == "own" else "own", 0)
            new = {"negative": max(now, 0), "positive": min(now, 0), "invert": -now, "copy": other, "swap": now}
            stage[s] = new.get(str(what), 0)

    def _watch(self, e: dict) -> None:
        k, side = e.get("k"), e.get("side")
        self._watch_order(e, k, side)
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

    def _watch_order(self, e: dict, k: object, side: object) -> None:
        """Terrain, the abilities they showed and the Speed boosts the events may have missed."""
        mon = to_id(e.get("mon"))
        if k == "field" and "terrain" in to_id(e.get("effect")):
            on = e.get("what") == "start"
            self.terrain = (
                to_id(e.get("effect")) if on else ("" if self.terrain == to_id(e.get("effect")) else self.terrain)
            )
        elif k == "ability" and side == "opp" and e.get("ability"):
            self.shown_ability[mon] = to_id(e.get("ability"))
        elif k == "enter" and side == "opp":
            self.unseen_boost.pop(mon, None)
            self.item_lost.pop(mon, None)
        elif k == "item" and side == "opp" and e.get("item"):
            if e.get("what") in ("received", "found"):
                self.item_lost.pop(mon, None)
            elif item_how(to_id(e["item"]), e.get("what")) in ("consumed", "removed"):
                self.item_lost[mon] = f"{to_id(e['item'])} on turn {self.turn_no}"
        elif self.boosting and (k in NO_BOOST or (k in ("boost", "boost_limit") and side == "opp"
                                                    and "spe" in (e.get("stats") or []))):  # fmt: skip
            self.boosting = None
        if k == "move":
            self._settle_boost()
            if side == "opp" and to_id(e.get("move")) in SPEED_UP and not e.get("called_by"):
                self.boosting = (mon, to_id(e.get("move")), self.turn_no)

    def _settle_boost(self) -> None:
        if self.boosting is not None:
            mon, move, turn = self.boosting
            self.unseen_boost[mon] = f"{move} on turn {turn}"
            self.boosting = None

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
    prio = {s: priority(tr, first[s], tr.snap[s]) for s in first}
    if prio["own"] != prio["opp"]:
        caveats.append(f"priority: theirs {prio['opp']}, ours {prio['own']}")
    caveats += hidden_priority(tr, first["opp"], opp) + (hidden_speed(tr, opp) if order[0] == "opp" else [])
    if first["opp"].get("disguised_as"):
        caveats.append(f"illusion: {opp['mon']} disguised as {first['opp']['disguised_as']}")
    if opp.get("unseen_boost"):
        caveats.append(f"speed boost not seen: {opp['unseen_boost']}")
    caveats += [f"order effect: {to_id(e.get('item') or e.get('ability'))}" for e in events if _order_event(e)]
    if own["speed"] is None:
        caveats.append("our speed unknown (or our ability or item changes order)")
    caveats += [c for c, on in ((f"their speed stage {opp['stage']:+d}", opp["stage"]),
                                ("they are paralysed", opp["par"]), ("their tailwind", opp["tailwind"])) if on]  # fmt: skip
    return {"turn": tr.turn_no, "our_mon": own["mon"], "our_speed": own["speed"], "their_mon": opp["mon"],
            "their_form": opp["form"], "they_moved_first": order[0] == "opp", "their_stage": opp["stage"],
            "their_par": opp["par"], "their_tailwind": opp["tailwind"], "caveats": caveats,
            "usable": not any(c.startswith(BLOCKING) for c in caveats)}  # fmt: skip


def priority(tr: CardTracker, e: dict, snap: dict) -> int:
    """A move's priority: the event's, else the table's; Grassy Glide +1 in Grassy Terrain."""
    move = to_id(e.get("move"))
    base = int(e.get("priority", tr.dex.priority.get(move, 0)))
    return base + int(bool(TERRAIN_PRIORITY.get(move)) and snap.get("terrain") == TERRAIN_PRIORITY.get(move))


def hidden_priority(tr: CardTracker, e: dict, snap: dict) -> list[str]:
    """Their move may have had priority from an ability of theirs that never shows (Prankster and the like): one
    their form can have, unless it showed another of that form's abilities."""
    move = tr.moves.get(to_id(e.get("move"))) or {}
    mon, form = snap["mon"], snap["form"]
    can = legal_abilities(form) or legal_abilities(mon)
    shown = tr.shown_ability.get(mon)
    return [f"possible priority: {ability} on {move.get('name') or to_id(e.get('move'))}"
            for ability, applies in PRIORITY_ABILITIES.items()
            if ability in can and applies(move) and not (shown and shown != ability and shown in can)]  # fmt: skip


def hidden_speed(tr: CardTracker, snap: dict) -> list[str]:
    """Their Speed may have doubled by an ability that never shows (Unburden, once its item is gone): one their
    form can have, unless it showed another of that form's abilities."""
    if not snap.get("item_lost"):
        return []
    mon, form = snap["mon"], snap["form"]
    can = legal_abilities(form) or legal_abilities(mon)
    shown = tr.shown_ability.get(mon)
    return [f"possible {ability}: lost {snap['item_lost']}" for ability in SPEED_ABILITIES
            if ability in can and not (shown and shown != ability and shown in can)]  # fmt: skip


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
    out["forms"] = sorted({f["their_form"] for f in use})
    out["contradiction"] = not speeds
    if speeds and any(f["they_moved_first"] for f in use):
        out["min_speed"] = min(speeds)
    if speeds and any(not f["they_moved_first"] for f in use):
        out["max_speed"] = max(speeds)
    if held in SPEED_ITEMS:
        out["assumes"] += f" (x{SPEED_ITEMS[held]})"
    return out

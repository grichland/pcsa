"""Items one battle rules out for each opposing Pokémon, for the builds sweep's cards (tools/builds_cards.py).

Not run on its own. An item that would have shown and did not is ruled out, with the evidence:
- Sitrus or Oran Berry: its HP fell below 50% and no item or heal followed (none while our Pokémon has Unnerve);
- Leftovers: it ended a turn on the field below 100% without healing (not a replacement sent in after the last move);
- Focus Sash: one hit of ours took it from 100% to 0%;
- White Herb: a stat of its fell and no item followed;
- a Choice item: it used two different moves in one stay on the field;
- Assault Vest: it used a status move;
- Life Orb: an attack of its hit us and it lost no HP after (not when it may have Sheer Force or Magic Guard);
- Rocky Helmet: a contact move of ours hit it and ours lost no HP after (not when ours has Magic Guard, Long Reach,
  Protective Pads or Punching Glove).
Conservative: once an item of its showed (held, consumed, removed, a Mega stone) or a move that may move or
suppress its item touched it (our Knock Off, Trick, Bug Bite ..., its own Trick, Fling, Recycle ...; not its own
Knock Off, which moves only ours), nothing more is ruled out for it; a species that may have Klutz is left alone.
No berry or Leftovers ruling under Heal Block. A hit is an HP loss straight after a move, before the rows of
anything else (end-of-turn damage, confusion); a Disguise bust is no hit. A `cause` row of residual damage comes
before its HP row, except Life Orb's, Leech Seed's and a binding move's, which follow it. Poison, burn, Leech Seed
and the like come after Leftovers at a turn's end; sandstorm before. A Pokémon that may have Regenerator comes back
at an HP not known. A Choice lock ends with Transform; a move Sleep Talk and the like called is not the user's
choice. Events are the prepared ones (tools/builds_events.py): Illusion's stints already belong to the Zoroark,
called moves carry `called_by`.
"""

from __future__ import annotations

from collections.abc import Callable

from builds_common import to_id

HALF_BERRIES = ("sitrusberry", "oranberry")
CHOICE = ("choiceband", "choicespecs", "choicescarf")
# moves that may move, use or suppress the user's own item, and the target's
OWN_ITEM_MOVES = frozenset({"trick", "switcheroo", "thief", "covet", "fling", "bestow", "recycle", "naturalgift",
                            "magicroom", "teatime", "stuffcheeks"})  # fmt: skip
TARGET_ITEM_MOVES = frozenset({"knockoff", "trick", "switcheroo", "thief", "covet", "bugbite", "pluck", "incinerate",
                               "corrosivegas", "embargo", "magicroom", "teatime"})  # fmt: skip
CAUSE_AFTER = frozenset(
    {
        "lostsomehp",
        "leechseed",
        "magmastorm",
        "firespin",
        "whirlpool",
        "sandtomb",
        "wrap",
        "bind",
        "infestation",
        "thundercage",
        "snaptrap",
        "clamp",
    }
)  # cause rows that follow their HP row
# end-of-turn damage after Leftovers has healed (poison, burn, Leech Seed, Curse, binding, Salt Cure ...)
LATE_RESIDUAL = CAUSE_AFTER - {"lostsomehp"} | {"psn", "tox", "brn", "curse", "nightmare", "saltcure", "baddreams"}
CUT = ("cause", "volatile_hit", "weather", "enter", "withdraw", "cant", "turn", "move")  # a move's hit ends here
NO_DAMAGE = frozenset({"disguise", "iceface"})  # took the hit for no damage
OHKO = frozenset({"fissure", "sheercold", "guillotine", "horndrill", "destinybond", "perishsong", "finalgambit"})
UNNERVE = frozenset({"unnerve", "asoneglastrier", "asonespectrier"})
NO_RECOIL = frozenset({"sheerforce", "magicguard"})
HELMET_SAFE = frozenset({"magicguard", "longreach", "protectivepads", "punchingglove"})
NOT_MOVES = frozenset({"struggle", "recharge"})
QUIET = ("result", "crit", "hits", "miss", "fail")  # rows of a move that say nothing of items


def cause_of(rows: list[dict], i: int) -> str | None:
    """The residual cause of the HP row rows[i] (psn, brn, stealthrock, lostsomehp ...), else None."""
    e = rows[i]

    def cause(x: dict) -> str | None:
        same = x.get("k") == "cause" and (x.get("side"), to_id(x.get("mon"))) == (e.get("side"), to_id(e.get("mon")))
        return to_id(x.get("effect")) if same else None

    before = cause(rows[i - 1]) if i > 0 else None
    after = cause(rows[i + 1]) if i + 1 < len(rows) else None
    return (before if before not in CAUSE_AFTER else None) or (after if after in CAUSE_AFTER else None)


def direct_hits(rows: list[dict], side: str, mon: str) -> list[dict]:
    """The HP losses of one Pokémon a move dealt: in the rows after it, up to the first row of anything else."""
    out = []
    for i, e in enumerate(rows):
        if e.get("k") in CUT:
            break
        if e.get("k") == "ability" and to_id(e.get("ability")) in NO_DAMAGE and to_id(e.get("mon")) == mon:
            return []
        if e.get("k") == "hp" and e.get("side") == side and to_id(e.get("mon")) == mon and e.get("dir") == "lost":
            out += [e] if cause_of(rows, i) is None else []
    return out


def window(rest: list[dict]) -> list[dict]:
    """The rows after one, up to the next move or turn."""
    out = []
    for e in rest:
        if e.get("k") in ("move", "turn"):
            break
        out.append(e)
    return out


def about(rows: list[dict], side: str, mon: str, *kinds: str) -> list[dict]:
    return [e for e in rows if e.get("side") == side and to_id(e.get("mon")) == mon and e.get("k") in kinds]


class ItemClues:
    """Fed one battle's events; `out` is per opposing mon id: item id -> {"turn", "why"} (the first evidence)."""

    def __init__(self, moves: dict[str, dict], own: list[dict], legal: Callable[[str], set[str]]) -> None:
        self.moves, self.legal = moves, legal
        self.own = {to_id(s.get("species")): s for s in own}
        self.out: dict[str, dict[str, dict]] = {}
        self.closed: set[str] = set()
        self.hp: dict[str, int] = {}
        self.hp_start: dict[str, int] = {}  # at the current turn's start
        self.used: dict[str, str] = {}
        self.active: dict[str, str] = {}
        self.turn = 0
        self.last_move: dict | None = None
        self.healblock: set[str] = set()
        self.shown: dict[str, str] = {}  # their mon -> the ability it showed

    def feed(self, events: list[dict]) -> dict[str, dict[str, dict]]:
        turn: list[dict] = []
        for i, e in enumerate(events):
            if not isinstance(e, dict):
                continue
            if e.get("k") == "turn":
                if turn:
                    self._turn_end(turn)
                turn, self.hp_start = [], dict(self.hp)
                self.turn = int(e.get("n") or self.turn + 1)
                continue
            turn.append(e)
            self._one(e, window(events[i + 1 :]))
        return self.out

    def rule(self, mon: str, items: tuple[str, ...], why: str) -> None:
        if not mon or mon in self.closed or "klutz" in self.legal(mon):
            return
        for item in items:
            self.out.setdefault(mon, {}).setdefault(item, {"turn": self.turn, "why": why})

    def _one(self, e: dict, after: list[dict]) -> None:
        k, side, mon = e.get("k"), e.get("side"), to_id(e.get("mon"))
        if k == "enter" and side in ("own", "opp"):
            if side == "opp":
                self._left(self.active.get("opp", ""), mon)
            self.active[side] = mon
        elif k in ("item", "mega_stone", "mega") and side == "opp":
            self.closed.add(mon)
        elif k in ("volatile", "volatile_end") and side == "opp" and to_id(e.get("effect")) == "healblock":
            (self.healblock.add if k == "volatile" else self.healblock.discard)(mon)
        elif k == "transform" and side == "opp":
            self.used.pop(mon, None)  # a Choice lock ends: the locked move is gone
        elif k == "ability" and side == "opp" and e.get("ability"):
            self.shown.setdefault(mon, to_id(e["ability"]))
        elif k == "move" and side in ("own", "opp"):
            self.last_move = e
            if not e.get("called_by"):
                self._move(e, side, mon, after)
        elif k == "hp" and side == "opp":
            self._hp(e, mon, after)
        elif (
            k == "boost"
            and side == "opp"
            and int(e.get("by") or 0) < 0
            and not about(after, "opp", mon, "item", "faint")
        ):
            self.rule(mon, ("whiteherb",), f"its {'/'.join(e.get('stats') or [])} fell and no White Herb showed")

    def _left(self, mon: str, new: str) -> None:
        """Their `mon` left the field for `new`: its stay ends; with Regenerator its HP is no longer known."""
        for gone in {mon, new}:
            self.used.pop(gone, None)
            self.healblock.discard(gone)
        can = self.legal(mon)
        if (
            mon
            and mon != new
            and "regenerator" in can
            and self.shown.get(mon, "regenerator") not in can - {"regenerator"}
        ):
            self.hp.pop(mon, None)

    def _move(self, e: dict, side: str, mon: str, after: list[dict]) -> None:
        mv = to_id(e.get("move"))
        if mv in (OWN_ITEM_MOVES if side == "opp" else TARGET_ITEM_MOVES):
            self.closed.add(mon if side == "opp" else self.active.get("opp", ""))
            return
        info = self.moves.get(mv) or {}
        if side == "own":
            self._contact(mon, mv, info, after)
            return
        if mv in NOT_MOVES:
            return
        if info.get("category") == "status":
            self.rule(mon, ("assaultvest",), f"used the status move {info.get('name', mv)}")
        first = self.used.setdefault(mon, mv)
        if first != mv:
            names = [(self.moves.get(m) or {}).get("name", m) for m in (first, mv)]
            self.rule(mon, CHOICE, f"used {names[0]} and {names[1]} without switching out")
        hit_us = bool(direct_hits(after, "own", self.active.get("own", "")))
        quiet = not about(after, "opp", mon, "hp", "item", "faint", "cause")
        if info.get("category") in ("physical", "special") and hit_us and quiet and not self.legal(mon) & NO_RECOIL:
            self.rule(mon, ("lifeorb",), f"hit us with {info.get('name', mv)} and lost no HP")

    def _contact(self, ours: str, mv: str, info: dict, after: list[dict]) -> None:
        target = self.active.get("opp", "")
        own = self.own.get(ours) or {}
        if (
            "contact" not in (info.get("flags") or [])
            or {to_id(own.get("ability")), to_id(own.get("item"))} & HELMET_SAFE
        ):
            return
        hit = bool(direct_hits(after, "opp", target))
        if hit and not about(after, "own", ours, "hp", "faint") and not any(x.get("k") == "item" for x in after):
            self.rule(
                target, ("rockyhelmet",), f"our contact move {info.get('name', mv)} hit it with no recoil to ours"
            )

    def _hp(self, e: dict, mon: str, after: list[dict]) -> None:
        before, now = e.get("before_pct"), e.get("after_pct")
        if not isinstance(now, int):
            return
        self.hp[mon] = now
        if e.get("dir") != "lost":
            return
        if before == 100 and now == 0 and self._last_hit_was_ours():
            self.rule(mon, ("focussash",), "knocked out in one hit from full HP")
        ours = to_id((self.own.get(self.active.get("own", "")) or {}).get("ability"))
        healed = [x for x in about(after, "opp", mon, "hp", "item", "faint") if x.get("dir") != "lost"]
        if 0 < now < 50 and ours not in UNNERVE and not healed and not self._heal_blocked(mon, after):
            self.rule(mon, HALF_BERRIES, f"fell to {now}% and no berry or heal followed")

    def _heal_blocked(self, mon: str, rows: list[dict]) -> bool:
        """Under Heal Block now, or from a row of `rows` (Psychic Noise's comes after its hit, before the berry)."""
        return mon in self.healblock or any(
            to_id(x.get("effect")) == "healblock" for x in about(rows, "opp", mon, "volatile")
        )

    def _last_hit_was_ours(self) -> bool:
        last = self.last_move
        return last is not None and last.get("side") == "own" and to_id(last.get("move")) not in OHKO

    def _turn_end(self, turn: list[dict]) -> None:
        """At a turn's end (a turn row follows), Leftovers would have healed the Pokémon left on the field, when it
        was below 100% before Leftovers: at the turn's start or after any HP loss but the end-of-turn damage that
        comes after Leftovers (poison, burn ...). Not a replacement sent in after the turn's last move, nor under
        Heal Block."""
        mon = self.active.get("opp", "")
        moves = [i for i, e in enumerate(turn) if e.get("k") == "move"]
        enters = [i for i, e in enumerate(turn) if e.get("k") == "enter" and e.get("side") == "opp"]
        if not mon or (enters and (not moves or enters[-1] > moves[-1])):
            return
        hit = any(e.get("k") == "hp" and e.get("side") == "opp" and to_id(e.get("mon")) == mon
                  and e.get("dir") == "lost" and cause_of(turn, i) not in LATE_RESIDUAL
                  for i, e in enumerate(turn))  # fmt: skip
        hp = self.hp.get(mon, 100)
        below = self.hp_start.get(mon, 100) < 100 or hit
        if not below or not 0 < hp < 100 or about(turn, "opp", mon, "faint", "item") or self._heal_blocked(mon, turn):
            return
        if not [x for x in about(turn, "opp", mon, "hp") if x.get("dir") == "restored"]:
            self.rule(mon, ("leftovers",), f"ended turn {self.turn} on the field at {hp}% without healing")

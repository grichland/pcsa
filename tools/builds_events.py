"""One battle's events made fit for the builds sweep's cards (tools/builds_cards.py), and what they reveal.

Not run on its own.
- fill_megas: a `mega` event the log reader wrote without its form gets one: the form whose stone the
  `mega_stone` event before it showed, else a later event's Mega form of the same Pokémon, else the species' only
  Mega. Charizard X/Y and the -Z forms need the stone.
- mark_called: a move Sleep Talk, Metronome and the like called gets `called_by` (the live reader leaves it out).
  Sleep Talk's still show one of the user's moves; the others' do not.
- unmask: Illusion. Zoroark (or Zoroark-Hisui) enters as another preview member until "illusion wore off"
  (a `volatile_end` event of effect illusion). Every opposing event of a stint (an `enter` up to the next) the
  Zoroark was in is the Zoroark's: its `mon` becomes the Zoroark's and `disguised_as` keeps the species it showed.
  A stint is the Zoroark's when Illusion wore off in it, or when the shown species used a move it cannot learn and
  the preview's one Illusion user can (a stint never revealed). The disguise then counts as brought only when it
  entered on its own.
- Reveals: what the prepared events showed of each of their Pokémon (moves, item, ability, Mega form, brought),
  keyed by preview species id, with the Illusion notes, the items ruled out (tools/builds_items.py) and the team
  context a card carries.
"""

from __future__ import annotations

import collections

from builds_common import Lex, to_id
from seen_builds import NOT_MOVES, species_key

from pcsa.battle import game

ILLUSION = ("zoroark", "zorua")  # base species ids whose ability is Illusion
# items used up when they activate (Air Balloon shows on entry; its pop is a `removed` row)
CONSUMED = ("berry", "focussash", "whiteherb", "mentalherb", "powerherb", "gem", "seed", "boosterenergy",
            "ejectbutton", "ejectpack", "redcard", "roomservice", "throatspray", "blunderpolicy", "weaknesspolicy",
            "adrenalineorb", "absorbbulb", "cellbattery", "luminousmoss", "snowball", "mirrorherb")  # fmt: skip
CALLERS = frozenset({"sleeptalk", "metronome", "copycat", "assist", "mirrormove", "mefirst", "naturepower"})
OWN_CALLERS = frozenset({"sleeptalk"})  # calling moves that call one of the user's own moves


def stone_forms(lex: Lex) -> dict[str, str]:
    """Mega stone id -> the Mega form id it makes."""
    out = {}
    for sid, sp in lex.species.items():
        if lex.is_mega(sid) and sp.get("requiredItem"):
            out[to_id(sp["requiredItem"])] = sid
    return out


def megas_of(mon: str, lex: Lex) -> list[str]:
    base = lex.base(mon)
    return sorted(sid for sid in lex.species if lex.is_mega(sid) and lex.base(sid) == base)


def fill_megas(events: list[dict], lex: Lex) -> list[dict]:
    """The events, each formless `mega` given the form it took (copies; the rest unchanged)."""
    stones = stone_forms(lex)
    last_stone: dict[tuple, str] = {}
    out = []
    for i, e in enumerate(events):
        key = (e.get("side"), to_id(e.get("mon")))
        if e.get("k") == "mega_stone" and e.get("stone"):
            last_stone[key] = to_id(e["stone"])
        elif e.get("k") == "mega" and not e.get("form") and key[1]:
            form = stones.get(last_stone.get(key, "")) or _later_form(events[i + 1 :], key, lex)
            if not form and len(megas := megas_of(key[1], lex)) == 1:
                form = megas[0]
            if form:
                e = {**e, "form": form, "form_from": "inferred"}
        out.append(e)
    return out


def _later_form(events: list[dict], key: tuple, lex: Lex) -> str | None:
    """A Mega form of the same Pokémon a later event names (its `mon` or a `form`)."""
    side, mon = key
    for e in events:
        if e.get("side") != side:
            continue
        for name in (to_id(e.get("mon")), to_id(e.get("form"))):
            if name and name != mon and lex.is_mega(name) and lex.base(name) == lex.base(mon):
                return name
    return None


def unmask(events: list[dict], preview: list[str], lex: Lex) -> tuple[list[dict], list[dict]]:
    """(the events with each Illusion stint given to the Zoroark, the disguises: {real, shown, turn, how}).

    A stint (an opposing `enter` up to the next) is a Zoroark's when Illusion wore off in it, or when the shown
    species used a move it cannot learn and the preview's one Illusion user that can (an earlier stint never
    revealed, or a Zoroark that left unrevealed)."""
    out = [dict(e) for e in events]
    turns, turn = [], 0
    for e in out:
        turn = int(e.get("n") or turn + 1) if e.get("k") == "turn" else turn
        turns.append(turn)
    starts = [i for i, e in enumerate(out) if e.get("k") == "enter" and e.get("side") == "opp"]
    disguises = []
    for start, end in zip(starts, [*starts[1:], len(out)][: len(starts)], strict=True):
        found = _disguise(out, start, end, preview, lex)
        if found is None:
            continue
        real, shown, at, how = found
        for x in out[start:end]:
            if x.get("side") == "opp" and to_id(x.get("mon")) == shown:
                x["mon"], x["disguised_as"] = real, shown
        disguises.append({"real": real, "shown": shown, "turn": turns[at], "how": how})
    return out, disguises


def _disguise(out: list[dict], start: int, end: int, preview: list[str], lex: Lex) -> tuple | None:
    """(the Zoroark, the species shown, the evidence's index, how it showed) for one stint, or None. Illusion
    wearing off first, else a move the shown species cannot learn."""
    shown, rows = to_id(out[start].get("mon")), range(start, end)
    found = next(((_illusionist(to_id(out[i].get("mon")), preview, lex), shown, i, "revealed") for i in rows
                  if out[i].get("side") == "opp" and out[i].get("k") == "volatile_end"
                  and to_id(out[i].get("effect")) == "illusion"), None)  # fmt: skip
    for i in rows if found is None else ():
        e, mv = out[i], to_id(out[i].get("move"))
        own = e.get("k") == "move" and e.get("side") == "opp" and to_id(e.get("mon")) == shown
        if own and mv and not e.get("called_by") and not game.can_learn(shown, mv):
            users = [p for p in preview if lex.base(p) in ILLUSION and game.can_learn(p, mv)]
            real = users[0] if len(users) == 1 else None
            found = (real, shown, i, f"used {lex.moves.get(mv, mv)}, which {lex.name(shown)} cannot learn")
            break
    if found is None or not found[0] or not shown or lex.base(shown) == lex.base(found[0]):
        return None
    return found


def mark_called(events: list[dict]) -> list[dict]:
    """The events, each move a calling move (Sleep Talk, Metronome ...) called given `called_by`: the next move of
    the same Pokémon in the same turn. The live reader does not write it."""
    out = [dict(e) for e in events]
    for i, e in enumerate(out):
        if e.get("k") != "move" or to_id(e.get("move")) not in CALLERS or e.get("called_by"):
            continue
        for x in out[i + 1 :]:
            if x.get("k") == "turn":
                break
            if x.get("k") == "move":
                if (x.get("side"), to_id(x.get("mon"))) == (e.get("side"), to_id(e.get("mon"))):
                    x["called_by"] = to_id(e.get("move"))
                break
    return out


def _illusionist(named: str, preview: list[str], lex: Lex) -> str | None:
    """The Zoroark the reveal names, else the preview's only Illusion user."""
    if named and lex.base(named) in ILLUSION:
        return next((p for p in preview if lex.base(p) == lex.base(named)), named)
    users = [p for p in preview if lex.base(p) in ILLUSION]
    return users[0] if len(users) == 1 else None


def prepare(events: list[dict], preview: list[str], lex: Lex) -> tuple[list[dict], list[dict]]:
    """mark_called, fill_megas then unmask."""
    return unmask(fill_megas(mark_called(events), lex), preview, lex)


class Reveals:
    """What one battle's events showed of each of their Pokémon, keyed by preview species id."""

    def __init__(self, preview: list[str], lex: Lex) -> None:
        self.preview, self.lex = preview, lex
        self.moves: dict[str, list[str]] = collections.defaultdict(list)
        self.item: dict[str, tuple[str, str]] = {}
        self.ability: dict[str, str] = {}
        self.mega: dict[str, str] = {}
        self.brought: set[str] = set()
        self.transformed: set[str] = set()
        self.received: dict[str, set[str]] = collections.defaultdict(set)  # items it got by Trick, Switcheroo, Thief
        self.disguises: list[dict] = []  # Illusion: {real, shown, turn} by preview species id
        self.ruled_out: dict[str, dict[str, dict]] = {}  # preview species id -> item id -> evidence

    def key(self, mon: str) -> str:
        return species_key(mon, self.preview, self.lex)

    def feed(self, events: list[dict]) -> None:
        for e in events:
            if isinstance(e, dict) and e.get("side") == "opp" and e.get("mon"):
                self._one(e, self.key(to_id(e["mon"])))

    def _one(self, e: dict, sp: str) -> None:
        k = e.get("k")
        if k == "enter":
            self.brought.add(sp)
        elif k == "transform":
            self.transformed.add(sp)
        elif k == "move" and e.get("called_by") in (None, *OWN_CALLERS) and sp not in self.transformed:
            mv = to_id(e.get("move"))
            if mv and mv not in NOT_MOVES and mv not in self.moves[sp]:
                self.moves[sp].append(mv)
        elif k == "ability" and e.get("ability"):
            self.ability.setdefault(sp, to_id(e["ability"]))
        elif k == "mega" and e.get("form"):
            self.mega[sp] = to_id(e["form"])
        elif k == "mega_stone" and e.get("stone"):
            self.item.setdefault(sp, (to_id(e["stone"]), "mega stone"))
        elif k == "item" and e.get("item") and e.get("what") in ("received", "found"):
            self.received[sp].add(to_id(e["item"]))  # not its own: what it later shows of this item is not either
        elif k == "item" and e.get("item") and to_id(e["item"]) not in self.received[sp]:
            self.item.setdefault(sp, (to_id(e["item"]), item_how(to_id(e["item"]), e.get("what"))))

    def revealed(self, sp: str) -> dict:
        lex = self.lex
        form = self.mega.get(sp)
        item, how = self.item.get(sp, (None, None))
        if form and item is None:
            item, how = to_id((lex.species.get(form) or {}).get("requiredItem")) or None, "mega stone"
        ab = self.ability.get(sp)
        if ab and ab not in lex.legal(sp):
            ab = None  # a Mega's own ability, or one it did not hold from the start
        return {"moves": [lex.moves.get(m, m) for m in self.moves.get(sp, [])],
                "item": lex.items.get(item, item) if item else None, "item_how": how,
                "ability": lex.abilities.get(ab, ab) if ab else None,
                "mega": lex.name(form) if form else None}  # fmt: skip

    def illusion(self, sp: str) -> dict | None:
        """What a Zoroark showed while in Illusion, or which Zoroark a disguise was."""
        lex = self.lex
        shown = [d for d in self.disguises if d["real"] == sp]
        if shown:
            return {"disguised_as": [lex.species_name(d["shown"]) for d in shown],
                    "revealed_on_turn": [d["turn"] for d in shown], "how": [d.get("how") for d in shown]}  # fmt: skip
        real = sorted({lex.species_name(d["real"]) for d in self.disguises if d["shown"] == sp})
        return {"was_disguise_of": real, "brought_itself": sp in self.brought} if real else None

    def items_ruled_out(self, sp: str) -> list[dict]:
        """Nothing once its item is known (a Mega's stone included): the rest is moot."""
        lex = self.lex
        if self.revealed(sp)["item"]:
            return []
        return [
            {"item": lex.items.get(item, item), **why} for item, why in sorted(self.ruled_out.get(sp, {}).items())
        ]

    def team(self) -> dict:
        """The team's Mega Evolution and confirmed items, for the Item Clause and the one-Mega rule."""
        lex, items = self.lex, {}
        for sp in self.preview:
            got = self.revealed(sp)
            if got["item"]:
                items[lex.species_name(sp)] = {"item": got["item"], "how": got["item_how"]}
        megas = [lex.species_name(sp) for sp in self.preview if sp in self.mega]
        return {"mega_used_by": megas[0] if megas else None, "confirmed_items": items}


def item_how(item: str, what: object) -> str:
    if what == "removed":
        return "removed"
    if what == "used" or any(item.endswith(c) or item == c for c in CONSUMED):
        return "consumed"
    return "shown"

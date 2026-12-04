"""Lookahead's evidence checks in its worlds (`notes.search`, Champions Gym LIVE.md "Search notes" 0.10), as
`pcsa watch` shows them.

- A world member whose nature and Speed points lookahead repaired to fit the turn order seen carries `repaired`
  (nature and points before and after, and the stat the points came from): a build no table holds, never one seen.
- A member's `dropped` names the evidence facts set aside because no build that agrees with its reveals passed them.
- A world id is `c<three>-d<draw>-r<redraws>`, with `-s` and four hex digits when a member was repaired. Worlds are
  matched between two replies on their `c<three>-d<draw>` part: a changed `-r` is the same world redrawn, a changed
  `-s` the same world repaired again; only a world whose `c<three>-d<draw>` is gone is gone.
Each key is added only where the note has the field, so a note without them gives the payload it gave before.
"""

from __future__ import annotations

import re
from math import isfinite

from pcsa.run.watch_names import pretty, to_id

STATS = ("HP", "Atk", "Def", "SpA", "SpD", "Spe")
SPEED = 5
TOP_REPAIRS = 3
WORLD_ID = re.compile(r"^(c\d+-d\d+)(?:-r(\d+))?(?:-s([0-9a-f]+))?$")


def _dict(value) -> dict:
    return value if isinstance(value, dict) else {}


def _list(value) -> list:
    return value if isinstance(value, list) else []


def _int(value) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int | float) or not isfinite(value):
        return None
    return int(value)


def _points(value) -> list[int] | None:
    found = [_int(x) for x in _list(value)]
    return [x for x in found if x is not None] if len(found) == len(STATS) and None not in found else None


def _nature(value, names: dict[str, str] | None) -> str | None:
    return pretty(value, names) if isinstance(value, str) and value else None


def _donor(value) -> str | None:
    """The stat the Speed points came from, by its short name; None when the note gives none."""
    if type(value) is int and 0 <= value < len(STATS):
        return STATS[value]
    if isinstance(value, str) and value:
        known = {to_id(s): s for s in STATS} | {"attack": "Atk", "defense": "Def", "spatk": "SpA", "spdef": "SpD",
                                                "speed": "Spe", "spa": "SpA", "spd": "SpD", "spe": "Spe"}  # fmt: skip
        return known.get(to_id(value), value[:12])
    return None


def repaired_of(member, names: dict[str, str] | None = None) -> dict | None:
    """The member's speed repair as the page shows it: the nature and the Speed points before and after, the six
    stat points before and after (`spread_*`) and the donor stat; None when the member was not repaired. Its keys
    are not the note's (`nature`, `points`), so the page payload never carries a world's raw build."""
    raw = _dict(member).get("repaired")
    if not isinstance(raw, dict):
        return None
    before, after = _points(raw.get("points_before")), _points(raw.get("points"))
    return {
        "nature_before": _nature(raw.get("nature_before"), names),
        "nature_after": _nature(raw.get("nature"), names),
        "spe_before": None if before is None else before[SPEED],
        "spe_after": None if after is None else after[SPEED],
        "spread_before": before,
        "spread_after": after,
        "donor": _donor(raw.get("donor")),
    }


def dropped_of(member) -> list[str]:
    """The evidence facts set aside for the member, as the note names them (`entry:intimidate`, `leftovers`, ...)."""
    return [f[:40] for f in _list(_dict(member).get("dropped")) if isinstance(f, str) and f]


def fact_view(fact: str, names: dict[str, str] | None = None) -> dict:
    """A dropped fact as the page shows it: the note's name, its kind (the part before ':') and what it names
    (`entry:intimidate`: the announcement, written out; None for the other kinds)."""
    kind, _, what = fact.partition(":")
    return {"fact": fact, "kind": kind, "what": pretty(what, names) if what else None}


def member_extras(member, names: dict[str, str] | None = None) -> dict:
    """The keys a world member adds to the page: `repaired` and `dropped`, each only when the note has it."""
    out: dict = {}
    repaired = repaired_of(member, names)
    if repaired is not None:
        out["repaired"] = repaired
    dropped = dropped_of(member)
    if dropped:
        out["dropped"] = [fact_view(f, names) for f in dropped]
    return out


# World ids -----------------------------------------------------------------------------------------------


def stable_id(world_id: str) -> str:
    """The `c<three>-d<draw>` part of a world id (the whole id when it has another form)."""
    found = WORLD_ID.match(world_id)
    return found.group(1) if found else world_id


def _suffixes(world_id: str) -> tuple[str | None, str | None]:
    found = WORLD_ID.match(world_id)
    return (found.group(2), found.group(3)) if found else (None, None)


def _change(before: str, after: str) -> dict:
    """How a world kept on its `c<three>-d<draw>` part changed its id: redrawn (`-r` changed) and its repair
    (`new`, `changed` or `removed`, from the `-s` suffix; None when that stayed)."""
    (r0, s0), (r1, s1) = _suffixes(before), _suffixes(after)
    repair = None if s0 == s1 else "new" if s0 is None else "removed" if s1 is None else "changed"
    return {"from": before, "to": after, "redrawn": r0 != r1, "repair": repair}


def match_worlds(now: list[str], previous: list[str]) -> tuple[list[str], list[dict]]:
    """(the previous ids whose `c<three>-d<draw>` is gone, the worlds kept on that part whose id changed)."""
    current = {stable_id(i): i for i in now}
    gone, changed = [], []
    for old in previous:
        new = current.get(stable_id(old))
        if new is None:
            gone.append(old)
        elif new != old:
            changed.append(_change(old, new))
    return gone, changed


# The opposing cards --------------------------------------------------------------------------------------


def belief_extras(members: list[tuple[dict, float]], whole: float, names: dict[str, str] | None = None) -> dict:
    """Per opposing species, from its (member, world weight) pairs over the worlds that hold it: `repaired`, the
    share of that weight whose build was repaired and the repairs (most weight first), and `dropped`, the facts
    set aside in any of them; each only when some world has it."""
    weight, repairs, facts = 0.0, {}, {}
    for member, w in members:
        repaired = repaired_of(member, names)
        if repaired is not None:
            weight += w
            key = repr(sorted(repaired.items()))
            entry = repairs.setdefault(key, [repaired, 0.0])
            entry[1] += w
        for fact in dropped_of(member):
            facts[fact] = facts.get(fact, 0.0) + w
    out: dict = {}
    if repairs:
        ranked = sorted(repairs.values(), key=lambda pair: -pair[1])[:TOP_REPAIRS]
        out["repaired"] = {"share": round(weight / whole, 4) if whole > 0 else None,
                           "repairs": [dict(r) for r, _ in ranked]}  # fmt: skip
    if facts:
        out["dropped"] = [fact_view(f, names) for f in sorted(facts, key=lambda f: (-facts[f], f))]
    return out

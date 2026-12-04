"""What CG's lookahead's worlds give each opposing Pokémon (watch_search.search_belief), as `pcsa watch` shows it.

Per member: the share of the worlds' weight that brings it, and its top items, abilities and moves, each a share
of those worlds' weight, not a chance (a move's share is the share of worlds that give it the move). A fact the
battle has revealed replaces its belief: a revealed item or ability leaves that list empty and a revealed move is
never listed again. An entry keeps `repaired` (the share of those worlds whose build lookahead repaired to fit the
turn order, and the repairs) and `dropped` (the evidence facts set aside) when it has them.
"""

from __future__ import annotations

from math import isfinite

from pcsa.run.watch_names import pretty, to_id

NO_ITEM = "No item"  # the "" item: holds nothing
EVIDENCE = ("repaired", "dropped")  # a worlds entry's speed repairs and dropped facts (watch_evidence.belief_extras)


def _p(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float) or not isfinite(value):
        return None
    return round(min(1.0, max(0.0, float(value))), 4)


def _pairs(value, names: dict[str, str], item: bool = False) -> list[dict]:
    """[[id, p], ...] as [{id, name, p}], highest first; malformed pairs are dropped."""
    out = []
    for pair in value if isinstance(value, list) else []:
        if not isinstance(pair, list | tuple) or len(pair) != 2 or not isinstance(pair[0], str):  # noqa: PLR2004
            continue
        p = _p(pair[1])
        if p is None:
            continue
        name = NO_ITEM if item and pair[0] == "" else pretty(pair[0], names)
        if name:
            out.append({"id": to_id(pair[0]), "name": name, "p": p})
    return sorted(out, key=lambda x: -x["p"])


def belief_index(entries) -> dict[str, dict]:
    """The belief entries by species id (an entry without a species belongs to no card)."""
    out: dict[str, dict] = {}
    for entry in entries if isinstance(entries, list) else []:
        if isinstance(entry, dict) and isinstance(entry.get("species"), str) and entry["species"]:
            out.setdefault(to_id(entry["species"]), entry)
    return out


def belief_view(entry: dict | None, member: dict | None, names: dict[str, str]) -> dict | None:
    """{source, brought, item, ability, moves} for one opposing member, with what it has revealed left out; None
    without an entry."""
    if not isinstance(entry, dict):
        return None
    member = member if isinstance(member, dict) else {}
    revealed_moves = {
        to_id(m[0]) for m in member.get("moves") or [] if isinstance(m, list | tuple) and m and isinstance(m[0], str)
    }
    item_known = member.get("item") is not None  # "" is known too: used up or removed
    ability_known = isinstance(member.get("ability"), str) and bool(member.get("ability"))
    moves = [m for m in _pairs(entry.get("moves"), names) if m["id"] not in revealed_moves]
    return {
        "source": "worlds",
        "brought": _p(entry.get("brought")),
        "item": [] if item_known else _pairs(entry.get("item"), names, item=True),
        "ability": [] if ability_known else _pairs(entry.get("ability"), names),
        "moves": moves,
        **{key: entry[key] for key in EVIDENCE if entry.get(key)},
    }

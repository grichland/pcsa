"""Lookahead's search with a scorer (`notes.cg.search` with a `scorer` block), as `pcsa watch` shows it.

With a scorer (Champions Gym contracts/SCORER.md section 9) lookahead searches `depth` turns and the matrix shows
the first: a world's `matrix` holds the pair values v(i, j) on the scorer's scale (bottom a lost game, top a won
one), `scores` and `actions[].score` the blended scores on that scale, and each world adds `odds` (their reply
odds, lined up with `theirs`) and `value` (its root's value). On top of watch_search's matrix:
- `scale` "scorer" and `scorer`: the scorer block (value, scale, blend, the counts and times, its own notes), with
  the value as `v` on -1..1 (which the page reads as a win chance (v + 1) / 2) and as
  `win`, the win chance itself;
- `p_cols`: a column's odds, the sum over the worlds of world weight times that world's odds of the reply (its
  Mega variant folded in), over the total weight of the worlds with odds; `p_left_out` the odds of replies that
  did not fit the columns; both None when no world has odds above 0. `col_share` stays the share of world weight
  that holds the reply. Within a world, a cell weights a move and its Mega variant by that world's odds;
- each world of `worlds.list` adds `win` (its root's value as a win chance) and `replies`, its likeliest replies.
A failed search answered by max damage carries `answered_by` "fallback" and a `reason` (SCORER.md section 9);
`search_failed` says so.
"""

from __future__ import annotations

from math import isfinite

from pcsa.run.watch_names import pretty, species_label
from pcsa.run.watch_search import ROUND, reply_key, search_matrix, worlds_of

COUNTS = ("positions", "history", "between", "replaced", "capped", "ended", "obs_ms", "scorer_ms")
NOTE_KEYS, NOTE_LIST = 12, 4
TOP_REPLIES = 4
FALLBACK = "fallback"
ORDER_KINDS = ("turn", "replace")
NOT_ASKED = ("repeated", "replayed", "last_resort")  # answered without asking the player: no search ran


def _number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if isfinite(value) else None


def _dict(value) -> dict:
    return value if isinstance(value, dict) else {}


def _list(value) -> list:
    return value if isinstance(value, list) else []


def _weight(world: dict) -> float:
    w = _number(world.get("weight"))
    return w if w is not None and w > 0 else 0.0


def scorer_of(search) -> dict | None:
    """The search's scorer block, else None (a search without a scorer)."""
    found = _dict(search).get("scorer")
    return found if isinstance(found, dict) else None


def scale_of(block) -> tuple[float, float] | None:
    """(bottom, top) of the scorer's scale when it is two numbers with bottom below top."""
    scale = _list(_dict(block).get("scale"))
    ends = [_number(x) for x in scale]
    if len(ends) != 2 or ends[0] is None or ends[1] is None or not ends[0] < ends[1]:  # noqa: PLR2004
        return None
    return ends[0], ends[1]


def win_chance(value, scale: tuple[float, float] | None) -> float | None:
    """A value on the scorer's scale as a win chance: bottom 0, top 1 (clamped)."""
    number = _number(value)
    if number is None or scale is None:
        return None
    return round(min(1.0, max(0.0, (number - scale[0]) / (scale[1] - scale[0]))), ROUND)


def scorer_value(search) -> float | None:
    """The scorer's value of the position on -1..1 (lost .. won), the unit the page's win chance reads; None
    without a scorer or a finite value."""
    block = scorer_of(search)
    chance = win_chance(_dict(block).get("value"), scale_of(block))
    return None if chance is None else round(2 * chance - 1, ROUND)


def world_odds(world: dict) -> dict[tuple[str, str], float] | None:
    """The world's reply odds by reply key (a move and its Mega variant summed); None when it has no odds lined up
    with its replies. An odd that is not a number or below 0 counts 0."""
    theirs, odds = _list(world.get("theirs")), world.get("odds")
    if not isinstance(odds, list) or len(odds) != len(theirs):
        return None
    out: dict[tuple[str, str], float] = {}
    for reply, p in zip(theirs, odds, strict=True):
        key, number = reply_key(reply), _number(p)
        if key is not None:
            out[key] = out.get(key, 0.0) + (number if number is not None and number > 0 else 0.0)
    return out


def merged_odds(search) -> dict[tuple[str, str], float] | None:
    """Their replies' odds over the worlds: per reply, the sum of world weight times the world's odds, over the
    total weight of the worlds with odds; None when no world has odds."""
    sums: dict[tuple[str, str], float] = {}
    total = 0.0
    for world in worlds_of(search):
        odds, w = world_odds(world), _weight(world)
        if odds is None or w <= 0:
            continue
        total += w
        for key, p in odds.items():
            sums[key] = sums.get(key, 0.0) + w * p
    return {k: v / total for k, v in sums.items()} if total > 0 else None


def scorer_header(search) -> dict:
    """The scorer block as the page shows it: value (as given, as v on -1..1 and as a win chance), scale, blend,
    counts and times, and the scorer's own notes (numbers and short lists of numbers only)."""
    block = scorer_of(search) or {}
    scale = scale_of(block)
    notes = _dict(block.get("notes"))
    kept = {}
    for key, value in list(notes.items())[:NOTE_KEYS]:
        if _number(value) is not None:
            kept[str(key)[:30]] = _number(value)
        elif isinstance(value, list) and len(value) <= NOTE_LIST and all(_number(x) is not None for x in value):
            kept[str(key)[:30]] = [_number(x) for x in value]
    return {
        "value": _number(block.get("value")),
        "v": scorer_value(search),
        "win": win_chance(block.get("value"), scale),
        "scale": list(scale) if scale else None,
        "blend": _number(block.get("blend")),
        **{key: _number(block.get(key)) for key in COUNTS},
        "notes": kept or None,
    }


def _reply_label(key: tuple[str, str], names: dict[str, str] | None) -> str:
    return species_label(key[1], names) if key[0] == "switch" else pretty(key[1], names)


def _worlds(out: dict, search: dict, names: dict[str, str] | None) -> None:
    """Each listed world's win chance and its likeliest replies with their odds."""
    scale = scale_of(scorer_of(search))
    by_id = {str(w.get("id") or ""): w for w in worlds_of(search)}
    for entry in _list(_dict(out.get("worlds")).get("list")):
        world = by_id.get(entry.get("id"), {})
        odds = {k: p for k, p in (world_odds(world) or {}).items() if p > 0}
        ranked = sorted(odds.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_REPLIES]
        entry["win"] = win_chance(world.get("value"), scale)
        entry["replies"] = [{"kind": k[0], "name": _reply_label(k, names), "p": round(p, ROUND)} for k, p in ranked]


def scorer_matrix(search, view=None, names: dict[str, str] | None = None, action=None) -> dict | None:
    """watch_search's matrix of a search with a scorer, columns picked and weighted by the merged reply odds (no
    column odds when no world has odds above 0: the columns then show only their share of the worlds)."""
    odds = merged_odds(search)
    odds = odds if odds and sum(odds.values()) > 0 else None
    out = search_matrix(search, view, names, action, odds=odds)
    if out is None:
        return None
    shown = sum(p for p in out["p_cols"] or [] if p is not None)
    out["scale"] = "scorer"
    out["p_left_out"] = round(max(0.0, sum(odds.values()) - shown), ROUND) if odds else None
    out["scorer"] = scorer_header(search)
    _worlds(out, search, names)
    return out


def search_failed(cg) -> str | None:
    """Why lookahead's search failed for this turn or replace reply (max damage then answered), else None: its note
    says `answered_by` "fallback". A reply answered without asking the player (repeated, replayed, last resort) ran
    no search, and a reply without a search note is not read as failed, as pcsa.cg.adapter.search_failure skips the
    same replies."""
    cg = _dict(cg)
    found = cg.get("search")
    if cg.get("kind") not in ORDER_KINDS or any(cg.get(k) for k in NOT_ASKED) or not isinstance(found, dict):
        return None
    if found.get("answered_by") != FALLBACK:
        return None
    reason = str(found.get("reason") or "no reason given")[:200]
    return f"the search failed ({reason})"

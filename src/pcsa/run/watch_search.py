"""What CG's built-in lookahead searched (`notes.cg.search`), as `pcsa watch` shows it.

Lookahead scores our actions against their replies in several worlds: each world is one guess of their three and
their builds, with a weight. Its numbers are reward sums (Pokémon standing, HP, plus or minus 100 for the result),
not win chances and not probabilities: it gives no value of the position and no chance of their replies.

- matrix: the dict shape watch_matrix.matrix_view gives the page, with `scale` "lookahead". Our rows are the page's
  11 (4 moves, the same 4 with Mega, 3 switches), the actions searched (`actions[].action`, named by `order`) and
  those a rule closed (`closed`, named from the Battle view); a row's score is the action's `score`, the worlds'
  weighted mean. Their columns are their replies merged over the worlds: a move (its Mega variant folded in, the two
  averaged plainly) or a switch to a species. A cell is the weighted mean of that reply's cells over the worlds that
  hold it (weights renormalised over those with a number); `col_share` is the share of world weight that holds the
  reply, which is not a chance they play it. The page has 4 move columns (revealed moves first, then those held in
  the most world weight) and 5 switch columns.
- belief: per opposing species, the worlds' builds in the entry format of watch_belief (brought, item, ability,
  moves as shares of world weight).
- worlds: each world's id, weight and three, the builds passed over by reason, and which of the previous reply's
  world ids are gone and which changed their id (redrawn or repaired), matched as watch_evidence says; a member
  repaired or with facts dropped carries them (watch_evidence.member_extras).
A malformed or partial note gives None or an empty part.
"""

from __future__ import annotations

from math import isfinite

from pcsa.run.watch_evidence import belief_extras, match_worlds, member_extras
from pcsa.run.watch_matrix import COLS, MEGA_AT, MEGA_SUFFIX, MOVES, ROWS, SWITCH_AT, row_label
from pcsa.run.watch_names import pretty, species_label, to_id

SWITCHES = COLS - MOVES
TOP_ITEMS, TOP_ABILITIES, TOP_MOVES = 3, 3, 8
ROUND = 4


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


def _row(value) -> int | None:
    return value if type(value) is int and 0 <= value < ROWS else None


def search_of(cg) -> dict | None:
    """notes.cg.search when it is a dict with a list of actions, else None."""
    found = _dict(cg).get("search")
    return found if isinstance(found, dict) and isinstance(found.get("actions"), list) else None


def worlds_of(search) -> list[dict]:
    return [w for w in _list(_dict(search).get("worlds")) if isinstance(w, dict)]


def reply_key(reply) -> tuple[str, str] | None:
    """('move', id) for a move (its Mega variant the same), ('switch', species id) for a switch, else None."""
    reply = _dict(reply)
    if reply.get("kind") == "move" and isinstance(reply.get("move"), str) and to_id(reply["move"]):
        return "move", to_id(reply["move"])
    if reply.get("kind") == "switch" and isinstance(reply.get("mon"), str) and to_id(reply["mon"]):
        return "switch", to_id(reply["mon"])
    return None


# Our rows ----------------------------------------------------------------------------------------------


def _members(view, side: str) -> list[dict]:
    return [m for m in _list(_dict(view).get(side)) if isinstance(m, dict)]


def _view_rows(view) -> list[str]:
    """Row ids the Battle view can name: our active's moves (and their Mega rows) and the bench by brought slot."""
    own = _members(view, "own")
    active = next((m for m in own if m.get("active") and not m.get("fainted")), {})
    moves = [to_id(m[0]) if isinstance(m, list | tuple) and m and isinstance(m[0], str) else "" for m in
             _list(active.get("moves"))]  # fmt: skip
    moves = (moves + [""] * MOVES)[:MOVES]
    picks = [i for i in _list(_dict(view).get("picks")) if type(i) is int and 0 <= i < len(own)]
    bench = [to_id(own[i].get("species") or "") for i in picks] + [""] * (ROWS - SWITCH_AT)
    return moves + [f"{m}{MEGA_SUFFIX}" if m else "" for m in moves] + bench[: ROWS - SWITCH_AT]


def _order_row(order, row: int) -> str:
    key = reply_key(order)
    if key is None:
        return ""
    if key[0] == "move":
        return f"{key[1]}{MEGA_SUFFIX}" if MEGA_AT <= row < SWITCH_AT else key[1]
    return key[1]


def _actions(search: dict) -> list[tuple[int, dict]]:
    """(row, action) of each searched action with a row in the page's layout."""
    out = []
    for action in search["actions"]:
        row = _row(_dict(action).get("action"))
        if row is not None:
            out.append((row, action))
    return out


def _closed(search: dict) -> dict[int, str]:
    out: dict[int, str] = {}
    for entry in _list(search.get("closed")):
        row = _row(_dict(entry).get("action"))
        if row is not None:
            out[row] = str(entry.get("rule") or "rule")[:40]
    return out


# Their columns -----------------------------------------------------------------------------------------


class _Column:
    """One reply of theirs merged over the worlds: the weight of the worlds that hold it and, per row, the weighted
    sum of the world's cell and the weight of the worlds with a number."""

    def __init__(self) -> None:
        self.weight = 0.0
        self.sums = [0.0] * ROWS
        self.weights = [0.0] * ROWS

    def cell(self, row: int) -> float | None:
        return round(self.sums[row] / self.weights[row], ROUND) if self.weights[row] > 0 else None


def _reply_weights(world: dict, by_odds: bool) -> list[float]:
    """Per reply of the world, its weight within a cell: its odds when `by_odds` and they line up with `theirs` (an
    odd that is not a number or below 0 counts 0), else 1."""
    theirs, odds = _list(world.get("theirs")), world.get("odds")
    if not by_odds or not isinstance(odds, list) or len(odds) != len(theirs):
        return [1.0] * len(theirs)
    return [p if p is not None and p > 0 else 0.0 for p in map(_number, odds)]


def _mean(pairs: list[tuple[float, float]]) -> float:
    """The mean of (value, weight) pairs by weight; plain when the weights add up to 0."""
    total = sum(w for _, w in pairs)
    return sum(v * w for v, w in pairs) / total if total > 0 else sum(v for v, _ in pairs) / len(pairs)


Cells = dict[tuple[str, str], list[float | None]]


def _world_cells(world: dict, rows: list[int | None], by_odds: bool) -> Cells | None:
    """The world's replies by key, each a cell per page row: a move and its Mega variant averaged, weighted by the
    world's odds of each when `by_odds` (a scorer's search); None when the world's matrix does not match its actions
    and replies."""
    theirs, matrix = _list(world.get("theirs")), world.get("matrix")
    if not isinstance(matrix, list) or len(matrix) != len(rows):
        return None
    if any(not isinstance(line, list) or len(line) != len(theirs) for line in matrix):
        return None
    weights = _reply_weights(world, by_odds)
    out: Cells = {}
    for key in {k for k in map(reply_key, theirs) if k is not None}:
        js = [j for j, reply in enumerate(theirs) if reply_key(reply) == key]
        cells: list[float | None] = [None] * ROWS
        for i, row in enumerate(rows):
            pairs = [(v, weights[j]) for j in js if (v := _number(matrix[i][j])) is not None]
            if row is not None and pairs:
                cells[row] = _mean(pairs)
        out[key] = cells
    return out


def _columns(search: dict, worlds: list[dict], by_odds: bool) -> tuple[dict[tuple[str, str], _Column], float]:
    rows = [_row(_dict(a).get("action")) for a in search["actions"]]
    columns: dict[tuple[str, str], _Column] = {}
    total = 0.0
    for world in worlds:
        w = _weight(world)
        total += w
        held = {k for k in map(reply_key, _list(world.get("theirs"))) if k is not None}
        for key in held:
            columns.setdefault(key, _Column()).weight += w
        cells = _world_cells(world, rows, by_odds)
        for key, line in (cells or {}).items():
            column = columns[key]
            for row, value in enumerate(line):
                if value is not None and w > 0:
                    column.sums[row] += w * value
                    column.weights[row] += w
    return columns, total


def _revealed_moves(view) -> list[str]:
    opp = _members(view, "opp")
    active = next((m for m in opp if m.get("active") and not m.get("fainted")), {})
    out = []
    for move in active.get("moves") or []:
        if isinstance(move, list | tuple) and move and isinstance(move[0], str) and to_id(move[0]) not in out:
            out.append(to_id(move[0]))
    return out


def _pick(columns: dict, kind: str, first: list[str], room: int, odds: dict | None = None) -> list[str]:
    """Up to `room` replies of a kind: those in `first`, then by their odds (when given), then by world weight."""
    found = odds or {}
    ranked = sorted((k[1] for k in columns if k[0] == kind),
                    key=lambda x: (-found.get((kind, x), 0.0), -columns[(kind, x)].weight, x))  # fmt: skip
    chosen = [x for x in first if (kind, x) in columns]
    chosen += [x for x in ranked if x not in chosen]
    return chosen[:room]


# The matrix --------------------------------------------------------------------------------------------


def _our_rows(searched: list[tuple[int, dict]], closed: dict[int, str], view) -> tuple[list[str], list, list[bool]]:
    """(row ids, scores rounded as the cells are, legal) of the page's 11 rows: the searched actions and those a rule
    closed."""
    named = _view_rows(view)
    rows = [""] * ROWS
    scores: list[float | None] = [None] * ROWS
    for row, entry in searched:
        rows[row] = _order_row(entry.get("order"), row) or named[row]
        score = _number(entry.get("score"))
        scores[row] = None if score is None else round(score, ROUND)
    for row in closed:
        rows[row] = rows[row] or named[row]
    legal = [bool(rows[i]) and (i in closed or any(r == i for r, _ in searched)) for i in range(ROWS)]
    return rows, scores, legal


def search_matrix(search, view=None, names: dict[str, str] | None = None, action=None, odds=None) -> dict | None:
    """The page's matrix from lookahead's search note (with the record's Battle `view` for revealed moves and the
    names of closed rows); None when the note has no actions. With `odds` (their replies' odds by reply key, from a
    scorer) the columns are picked by them, `p_cols` holds them, and within a world a cell weights a move and its
    Mega variant by the world's odds."""
    if not isinstance(search, dict) or not isinstance(search.get("actions"), list):
        return None
    searched, closed = _actions(search), _closed(search)
    if not searched and not closed:
        return None
    rows, scores, legal = _our_rows(searched, closed, view)
    columns, total = _columns(search, worlds_of(search), odds is not None)
    revealed = _revealed_moves(view)
    moves = _pick(columns, "move", revealed, MOVES, odds)
    switches = _pick(columns, "switch", [], SWITCHES, odds)
    keys = [("move", m) for m in moves] + [None] * (MOVES - len(moves))
    keys += [("switch", s) for s in switches] + [None] * (SWITCHES - len(switches))
    cols = [k[1] if k else "" for k in keys]
    kinds = ["move"] * MOVES + ["switch"] * SWITCHES
    cells = [[columns[k].cell(i) if k and legal[i] else None for k in keys] for i in range(ROWS)]
    chosen = _row(search.get("chosen"))
    chosen = chosen if chosen is not None else _row(action)
    row_labels = [species_label(r, names) if i >= SWITCH_AT else row_label(r, names) for i, r in enumerate(rows)]
    col_labels = [species_label(c, names) if j >= MOVES and c else pretty(c, names) for j, c in enumerate(cols)]
    return {
        "scale": "lookahead",
        "rows": rows,
        "row_labels": row_labels,
        "legal": legal,
        "rule_closed": [i in closed for i in range(ROWS)],
        "closed_rule": [closed.get(i) for i in range(ROWS)],
        "cols": cols,
        "col_labels": col_labels,
        "col_kind": kinds,
        "shown": [bool(c) and k == "move" and c in revealed for c, k in zip(cols, kinds, strict=True)],
        "believed": [bool(c) and k == "move" and c not in revealed for c, k in zip(cols, kinds, strict=True)],
        "col_legal": [bool(c) for c in cols],
        "col_share": [round(columns[k].weight / total, ROUND) if k and total > 0 else None for k in keys],
        "p_cols": None if odds is None else [round(odds.get(k, 0.0), ROUND) if k else None for k in keys],
        "cells": cells,
        "probs": None,
        "scores": scores,
        "chosen": chosen,
        "played": chosen,
        "mega_p": None,
        "tau": None,
        "opp_top": None,
        "opp_temperature": None,
        "masked": None,
        "search": None,
        "choice": None,
        "lookahead": {
            **{key: _number(search.get(key)) for key in ("ms", "steps", "depth", "world_count")},
            "left_out": sum(1 for k in columns if k[1] not in (moves if k[0] == "move" else switches)),
        },
        "worlds": worlds_view(search, names),
    }  # fmt: skip


# The worlds --------------------------------------------------------------------------------------------


def _world_ids(search) -> list[str]:
    return [str(w["id"]) for w in worlds_of(search) if isinstance(w.get("id"), str) and w["id"]]


def worlds_view(search, names: dict[str, str] | None = None) -> dict:
    """The worlds by weight (id, weight, their three: species, shown, item), the builds passed over summed by
    reason, and `replaced` (filled by `replaced_worlds` when the previous reply is known)."""
    found, reasons, passed = [], {}, 0
    total = sum(_weight(w) for w in worlds_of(search))
    for world in worlds_of(search):
        three = []
        for member in _list(world.get("three")):
            member = _dict(member)
            species = str(member["mon"]) if isinstance(member.get("mon"), str) else ""
            item = member.get("item")
            three.append({
                "species": to_id(species),
                "name": species_label(species, names) if species else "?",
                "shown": bool(member.get("shown")),
                "item": None if item is None else ("No item" if item == "" else pretty(str(item), names)),
                "given": bool(member.get("given")),
                **member_extras(member, names),
            })  # fmt: skip
            passed += int(_number(member.get("passed_over")) or 0)
            for reason, count in _dict(member.get("reasons")).items():
                reasons[str(reason)] = reasons.get(str(reason), 0) + int(_number(count) or 0)
        found.append({
            "id": str(world.get("id") or ""),
            "weight": round(_weight(world), ROUND),
            "share": round(_weight(world) / total, ROUND) if total > 0 else None,
            "three": three,
        })  # fmt: skip
    found.sort(key=lambda w: (-w["weight"], w["id"]))
    return {"list": found, "passed_over": passed, "reasons": {k: v for k, v in reasons.items() if v},
            "replaced": None}  # fmt: skip


def replaced_worlds(search, previous) -> tuple[list[str] | None, list[dict]]:
    """(the previous reply's world ids whose `c<three>-d<draw>` is not in this one: the three it stood for is no
    longer possible or the draw is gone; those kept on that part whose id changed: redrawn or repaired); (None, [])
    without both."""
    if not isinstance(search, dict) or not isinstance(previous, dict):
        return None, []
    return match_worlds(_world_ids(search), _world_ids(previous))


# The opposing cards ------------------------------------------------------------------------------------


def _shares(counts: dict[str, float], whole: float, top: int) -> list[list]:
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:top]
    return [[key, round(w / whole, ROUND)] for key, w in ranked]


def search_belief(search) -> list[dict]:
    """Per opposing species in the worlds, the belief entry of watch_belief: brought = the weight of the worlds
    whose three holds it; item, ability and moves = their share of that weight (no item: ""; the fixed rule's null
    item or ability is left out). No lead: lookahead names none. `source` says the entries come from worlds."""
    worlds = worlds_of(search)
    total = sum(_weight(w) for w in worlds)
    if total <= 0:
        return []
    acc: dict[str, dict] = {}
    held: dict[str, list[tuple[dict, float]]] = {}
    for world in worlds:
        w = _weight(world)
        for member in _list(world.get("three")):
            member = _dict(member)
            species = to_id(str(member["mon"])) if isinstance(member.get("mon"), str) else ""
            if not species or w <= 0:
                continue
            entry = acc.setdefault(species, {"weight": 0.0, "item": {}, "ability": {}, "moves": {}})
            entry["weight"] += w
            held.setdefault(species, []).append((member, w))
            item, ability = member.get("item"), member.get("ability")
            if isinstance(item, str):
                entry["item"][to_id(item)] = entry["item"].get(to_id(item), 0.0) + w
            if isinstance(ability, str) and ability:
                entry["ability"][to_id(ability)] = entry["ability"].get(to_id(ability), 0.0) + w
            for move in {to_id(m) for m in _list(member.get("moves")) if isinstance(m, str) and to_id(m)}:
                entry["moves"][move] = entry["moves"].get(move, 0.0) + w
    return [
        {
            "species": species,
            "source": "worlds",
            "brought": round(min(1.0, e["weight"] / total), ROUND),
            "lead": None,
            "item": _shares(e["item"], e["weight"], TOP_ITEMS),
            "ability": _shares(e["ability"], e["weight"], TOP_ABILITIES),
            "moves": _shares(e["moves"], e["weight"], TOP_MOVES),
            **belief_extras(held[species], e["weight"]),
        }
        for species, e in sorted(acc.items(), key=lambda kv: (-kv[1]["weight"], kv[0]))
    ]

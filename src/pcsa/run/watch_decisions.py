"""The decision records of one battle as `pcsa watch` lists them: `battle-N/decisions/NNNN-<kind>.json`.

A record has the choice, order sent, legal orders, degrade rung and the player's notes. A player through CG keeps
CG's reply notes under `notes.cg`; they are mapped to the names the page reads (rule, v, ms, fallback, why, matrix).
A reply of CG's lookahead carries its search (`search`): its matrix comes from watch_search, with no value; with a
scorer, from watch_scorer, with the scorer's value as v and their reply odds. A lookahead search that failed (max
damage answered) is a fallback with its reason; one answered without a search (`answered_by` "single": one legal
choice, or "none") says so as `unsearched`. A same-turn retry CG answered with its earlier answer (`repeated`,
no search) is `again`; watch_battle fills in the earlier decision's matrix. Older runs' `cg.net` and `cg.model`
notes are not shown. Flat notes of other players are shown as written. Missing or half-written records are skipped.
Read-only.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from math import isfinite
from pathlib import Path

from pcsa.run.watch_names import names_of, order_view
from pcsa.run.watch_scorer import scorer_matrix, scorer_of, scorer_value, search_failed
from pcsa.run.watch_search import search_matrix, search_of

NAMED = ("rule", "why", "v", "ms", "matrix")
CG_REST = ("cg_ms", "sent", "attempt", "dropped_replies")
CG_COUNTS = ("anomalies", "corrections")
CONTROLLER_FALLBACK = ("builtin", "screen", "blind")  # degrade rungs where the controller chose, not the player
VALUE_WIDTH = 120
UNSEARCHED = ("single", "none")  # CG answered without a search (SCORER.md section 9)
LOGS = ("battle_log.txt", "log.txt")  # written when the battle ends; saved after every visit to the log


def _number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if isfinite(value) else None


def _plain(value) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text[:VALUE_WIDTH]


def _order(text) -> str:
    return str(text or "").removeprefix("/choose ").strip()


def _strings(value) -> list[str]:
    return [_order(x) if isinstance(x, str) else _plain(x) for x in value] if isinstance(value, list) else []


def _text(notes: dict, key: str) -> str | None:
    return _plain(notes[key]) if notes.get(key) is not None else None


def _dict(value) -> dict:
    return value if isinstance(value, dict) else {}


def _controller_fallback(record: dict) -> str | None:
    """Why the controller chose instead of the player (the record's live.fallback, else its degrade and reason)."""
    found = _dict(_dict(record.get("live")).get("fallback"))
    if found.get("reason"):
        return _plain(found["reason"])
    if record.get("degrade") in CONTROLLER_FALLBACK:
        return _plain(record.get("reason") or record["degrade"])
    return None


def _unsearched(cg: dict) -> str | None:
    """How CG answered without a search, "single" (one legal choice: a forced replace with one Pokémon left, run
    20261204-151740 battle-1 decision 5) or "none", else None."""
    answered = _dict(cg.get("search")).get("answered_by")
    return answered if answered in UNSEARCHED else None


def cg_notes_view(notes: dict, record: dict, names: dict[str, str] | None) -> dict:
    """The page's view of CG's reply notes (`notes.cg`): lookahead's search and the controller's own keys."""
    cg = notes["cg"]
    controller = _controller_fallback(record)
    search = search_of(cg)  # a value only with a scorer
    failed = search_failed(cg)
    read = scorer_matrix if scorer_of(search) else search_matrix
    matrix = read(search, cg.get("view"), names, cg.get("action")) if search else None
    rest = [{"key": k, "value": _plain(notes[k])} for k in CG_REST if notes.get(k) is not None]
    counts = {k: cg.get(k) for k in CG_COUNTS}
    if "cg_anomalies" in notes:  # the battle's own; CG's count runs on across battles
        counts["anomalies"] = notes["cg_anomalies"]
    rest += [{"key": k, "value": _plain(v)} for k, v in counts.items() if v]
    if controller:
        rest.append({"key": "fallback_rule", "value": _plain(record.get("degrade") or "controller")})
    elif failed:
        rest.append({"key": "fallback", "value": "max damage"})
    player = cg.get("player")
    return {
        "rule": player if isinstance(player, str) and player else None,
        "fallback": controller is not None or failed is not None,
        "why": controller or failed,
        "v": scorer_value(search),
        "ms": _number(_dict(search).get("ms")),
        "matrix": matrix,
        "unsearched": None if matrix else _unsearched(cg),
        "again": {"sequence": None} if cg.get("repeated") and search is None else None,
        "rest": rest,
    }


def notes_view(notes, names: dict[str, str] | None = None, record: dict | None = None) -> dict | None:
    """The page's numbers and matrix when present and every other note as a (key, value) pair. `names` and
    `record` (the decision record's) name the matrix rows and say why the controller chose when it did."""
    if not isinstance(notes, dict) or not notes:
        return None
    record = record if isinstance(record, dict) else {}
    if isinstance(notes.get("cg"), dict):
        return cg_notes_view(notes, record, names)
    rule = notes.get("rule")
    controller = _controller_fallback(record)
    rest = [{"key": str(k), "value": _plain(v)} for k, v in notes.items() if k not in NAMED]
    if controller is not None:  # the reason is the banner's text; "played by" names the rung
        rest = [r for r in rest if r["key"] != "fallback"]
        rest.append({"key": "fallback_rule", "value": _plain(record.get("degrade") or "controller")})
    return {
        "rule": str(rule) if rule is not None else None,
        "fallback": (isinstance(rule, str) and rule.endswith(":fallback")) or controller is not None,
        "why": _text(notes, "why") or controller,
        "v": _number(notes.get("v")),
        "ms": _number(notes.get("ms")),
        "matrix": None,
        "unsearched": None,
        "again": None,
        "rest": rest,
    }


def read_json(path: Path) -> dict | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def row_of(data: dict, mtime: float) -> dict:
    """One line of the decision list: orders carry the written names of their moves and Pokémon."""
    names = names_of(data)
    chosen = order_view(_order(data.get("order") or data.get("choice")), names)
    return {
        "sequence": data.get("sequence"),
        "kind": data.get("kind"),
        "turn": data.get("turn"),
        "visit": data.get("visit"),
        "choice": data.get("choice"),
        "order": chosen["order"],
        "label": chosen["label"],
        "order_kind": chosen["kind"],
        "degrade": data.get("degrade"),
        "reason": data.get("reason"),
        "legal": [order_view(o, names) for o in _strings(data.get("legal"))],
        "dropped": [order_view(o, names) for o in _strings(data.get("dropped"))],
        "warnings": _strings(data.get("warnings")),
        "notes": notes_view(data.get("notes"), names, data),
        "ts": datetime.fromtimestamp(mtime, UTC).isoformat(),
        "timing": None,
    }


def decision_files(battle_dir: Path | None) -> list[Path]:
    folder = battle_dir / "decisions" if battle_dir is not None else None
    try:
        return sorted(folder.glob("*.json")) if folder is not None and folder.is_dir() else []
    except OSError:
        return []


def folder_key(battle_dir: Path | None) -> tuple:
    """Cheap change detector for a battle folder: its newest decision record, its battle log and its preview."""
    if battle_dir is None:
        return ()
    files = decision_files(battle_dir)
    stamps = []
    for path in [*files[-1:], *(battle_dir / name for name in (*LOGS, "team_preview.json"))]:
        try:
            stat = path.stat()
            stamps.append((path.name, stat.st_mtime_ns, stat.st_size))
        except OSError:
            stamps.append((path.name, 0, 0))
    return (str(battle_dir), len(files), *stamps)


class DecisionRows:
    """Decision-list rows of battle folders, each record parsed once per version of its file."""

    def __init__(self) -> None:
        self._cache: dict[Path, tuple[tuple[int, int], dict]] = {}

    def rows(self, battle_dir: Path | None) -> list[dict]:
        out = []
        for path in decision_files(battle_dir):
            try:
                stat = path.stat()
            except OSError:
                continue
            stamp = (stat.st_mtime_ns, stat.st_size)
            cached = self._cache.get(path)
            if cached is None or cached[0] != stamp:
                data = read_json(path)
                if data is None:  # half written: the next pass reads it
                    continue
                cached = (stamp, row_of(data, stat.st_mtime))
                self._cache[path] = cached
            out.append(dict(cached[1]))
        return out

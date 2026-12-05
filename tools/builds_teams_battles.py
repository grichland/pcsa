"""What a battle's folder (output/runs/<run>/battle-N/) and the evidence cards say about one battle, for the team
layer (tools/builds_teams.py): our team, the outcome and where it came from, our rating before, who they brought
and led, the turns, and the items the battle ruled out per opposing species. Not run on its own.

The outcome comes from battle_log.txt, else the run's events.jsonl battle_end, else the battle_end pcsa sent CG
(whose result "forfeit" is the OPPONENT's forfeit: pcsa.live.battle_events.END_RESULTS), else our rating: the
rating after the battle (own_rank_after, else the next battle of the run's own_rank_before) above the rating
before is a win, below it a loss. pcsa never records a forfeit of ours.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from builds_common import to_id
from builds_events import prepare
from seen_builds import species_key

MAX_BROUGHT = 3
OUTCOMES = ("win", "loss", "opponent_forfeit")
CG_RESULTS = {"win": "win", "loss": "loss", "forfeit": "opponent_forfeit"}  # END_RESULTS inverted


def read_rows(path: Path) -> list[dict]:
    """The messages of a cg-messages.jsonl (rows with a `message` object)."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and isinstance(row.get("message"), dict):
            rows.append(row)
    return rows


def battle_folders(runs: Path) -> dict[str, tuple[str, Path]]:
    """battle id -> (run, battle folder) of every battle folder with a battle_id.json."""
    out = {}
    for f in sorted(runs.glob("*-run/battle-*/battle_id.json")):
        try:
            bid = str(json.loads(f.read_text(encoding="utf-8"))["battle_id"])
        except (ValueError, KeyError, TypeError):
            continue
        out[bid] = (f.parent.parent.name, f.parent)
    return out


def log_header(folder: Path) -> dict[str, str]:
    """battle_log.txt's "key: value" header lines (empty when there is no log)."""
    path = folder / "battle_log.txt"
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("==="):
            break
        key, sep, value = line.partition(": ")
        if sep and not key.startswith("#"):
            out[key.strip()] = value.strip()
    return out


def rating_of(rank: str | None) -> float | None:
    """1640.136 from "tier=Master Ball; rank=4; placement=unknown; rating=1640.136"; None when unknown."""
    m = re.search(r"rating=([0-9.]+)", rank or "")
    return float(m.group(1)) if m else None


def _number(header: dict, folder: Path) -> str:
    return header.get("battle_number") or folder.name.removeprefix("battle-")


def outcome_by_rating(header: dict, folder: Path) -> str | None:
    """ "win" or "loss" from our rating after the battle against before it; None when either is unknown or equal."""
    before = rating_of(header.get("own_rank_before"))
    after = rating_of(header.get("own_rank_after"))
    if after is None and _number(header, folder).isdigit():
        after = rating_of(
            log_header(folder.parent / f"battle-{int(_number(header, folder)) + 1}").get("own_rank_before")
        )
    if before is None or after is None or after == before:
        return None
    return "win" if after > before else "loss"


def outcome_of(header: dict, folder: Path, sent: list[dict]) -> tuple[str, str | None]:
    """(the outcome, where it came from: "log", "events", "cg" or "rating"; ("unknown", None) when nothing says)."""
    if header.get("outcome") in OUTCOMES:
        return header["outcome"], "log"
    events = folder.parent / "events.jsonl"
    if events.is_file():
        for line in events.read_text(encoding="utf-8").splitlines():
            if '"battle_end"' not in line:
                continue
            e = json.loads(line)
            if (
                e.get("event") == "battle_end"
                and str(e.get("battle")) == _number(header, folder)
                and e.get("outcome") in OUTCOMES
            ):
                return e["outcome"], "events"
    end = next((m for m in sent if m.get("type") == "battle_end"), {})
    if end.get("result") in CG_RESULTS:
        return CG_RESULTS[end["result"]], "cg"
    by_rating = outcome_by_rating(header, folder)
    return (by_rating, "rating") if by_rating else ("unknown", None)


def brought_of(events: list[dict], preview: list[str], lex) -> list[str]:
    """The preview species ids of their Pokémon that came out, in order of appearance (at most three)."""
    events, _ = prepare(events, preview, lex)
    out: list[str] = []
    for e in events:
        if e.get("k") == "enter" and e.get("side") == "opp" and e.get("mon"):
            sp = species_key(to_id(e["mon"]), preview, lex)
            if sp in preview and sp not in out:
                out.append(sp)
    return out[:MAX_BROUGHT]


def read_battle(bid: str, run: str, folder: Path, lex) -> dict:
    """What a battle folder says: run, our team, outcome and its source, rating, the preview, who they brought
    (species ids) and the turns."""
    header = log_header(folder)
    rows = read_rows(folder / "cg-messages.jsonl") if (folder / "cg-messages.jsonl").is_file() else []
    sent = [r["message"] for r in rows if r.get("dir") == "sent"]
    start = next((m for m in sent if m.get("type") == "battle_start"), {})
    preview = [to_id(s) for s in start.get("opp_preview") or []]
    raw = [e for m in sent if m.get("type") == "events" for e in m.get("events") or [] if isinstance(e, dict)]
    turns = [int(e.get("n") or 0) for e in raw if e.get("k") == "turn"]
    outcome, source = outcome_of(header, folder, sent)
    return {"battle_id": bid, "run": run, "our_team": header.get("own_team"), "outcome": outcome,
            "outcome_source": source, "rating_before": rating_of(header.get("own_rank_before")),
            "preview": preview, "brought": brought_of(raw, preview, lex) if preview else [],
            "turns": max(turns) if turns else None}  # fmt: skip


def ruled_out(cards: dict[str, dict]) -> dict[str, dict[str, list[str]]]:
    """battle id -> {species id: the items its card rules out, sorted} for every battle with a card (an empty dict
    when no card of the battle rules anything out)."""
    out: dict[str, dict[str, list[str]]] = {}
    for card in cards.values():
        items = sorted({str(r["item"]) for r in card.get("items_ruled_out") or [] if r.get("item")})
        mine = out.setdefault(str(card["battle_id"]), {})
        if items:
            mine[str(card["species_id"])] = items
    return out

"""`pcsa watch` panels over a run: old records, win rates, the battle log and the page's scripts."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from pcsa.common import paths
from pcsa.run.watch import ASSETS, STATIC, RunReader
from pcsa.run.watch_decisions import notes_view
from pcsa.run.watch_events import EventScan
from pcsa.run.watch_log import log_view, parse, side_of

FIXTURE = paths.repo_root() / "tests" / "fixtures" / "watch_run"


@pytest.fixture
def run(tmp_path: Path) -> Path:
    return Path(shutil.copytree(FIXTURE, tmp_path / "20261118-162900-neural-148"))


def record_of(name: str) -> dict:
    return json.loads((FIXTURE / name).read_text(encoding="utf-8"))


def test_an_old_neural_record_shows_no_matrix_and_no_value() -> None:
    """Older runs carry the neural player's `cg.net` and `cg.model`: the page shows the rule and CG's keys only."""
    record = record_of("battle-1/decisions/0002-action.json")
    notes = notes_view(record["notes"], None, record)
    assert notes is not None and notes["matrix"] is None and notes["v"] is None and notes["ms"] is None
    assert notes["rule"] == record["notes"]["cg"]["player"] and notes["fallback"] is False
    assert {r["key"] for r in notes["rest"]} >= {"cg_ms", "sent", "attempt"}
    cg = {"action": 2, "player": "neural:x.pt", "model": {"fallback": {"reason": "timeout", "player": "tower"}}}
    old = notes_view({"cg_ms": 3.0, "cg": cg})
    assert old is not None and old["fallback"] is False and old["why"] is None and old["matrix"] is None
    builtin = notes_view({"cg": {"player": "tower"}})
    assert builtin is not None and builtin["rule"] == "tower"
    assert builtin["fallback"] is False and builtin["v"] is None


def test_the_anomaly_count_shown_is_the_battle_s_own() -> None:
    """CG's notes.anomalies runs on across battles; pcsa's `cg_anomalies` is the battle's own and is shown instead
    (nothing when 0); an older record without it shows CG's count."""
    cg = {"player": "lookahead", "anomalies": 5, "corrections": 1}

    def shown(notes: dict) -> dict:
        view = notes_view(notes)
        assert view is not None
        return {r["key"]: r["value"] for r in view["rest"] if r["key"] in ("anomalies", "corrections")}

    assert shown({"cg": cg, "cg_anomalies": 0}) == {"corrections": "1"}
    assert shown({"cg": cg, "cg_anomalies": 1}) == {"anomalies": "1", "corrections": "1"}
    assert shown({"cg": cg}) == {"anomalies": "5", "corrections": "1"}


def test_the_decision_list_of_an_old_run_has_no_matrix(run: Path) -> None:
    state = RunReader(run).state(battle=3)
    assert state["decision"]["notes"]["matrix"] is None
    assert all(r["notes"]["matrix"] is None and r["notes"]["v"] is None for r in state["decisions"])


# Win rates ------------------------------------------------------------------------------------------


def line(**event) -> str:
    return json.dumps({"ts": "2026-11-18T22:00:00.000+00:00", "level": "INFO", **event}) + "\n"


def test_win_rates_over_the_run_and_the_last_ten(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    outcomes = ["win", "loss", "loss", "loss", "win", "opponent_forfeit", "draw", "win", "loss", "win", "win", "win"]
    path.write_text("".join(line(event="battle_end", battle=i + 1, outcome=o) for i, o in enumerate(outcomes)))
    scan = EventScan(path)
    scan.refresh()
    view = scan.winrate_view()
    assert (view["battles"], view["wins"], view["rate"]) == (12, 7, 0.5833)
    assert view["recent"] == {"battles": 10, "wins": 6, "rate": 0.6} and view["streak"] == 3


def test_fixture_run_win_rate(run: Path) -> None:
    state = RunReader(run).state()
    assert (
        state["winrate"]["battles"] == 3 and state["winrate"]["rate"] == 0.3333 and state["winrate"]["streak"] == -2
    )


# The battle log -------------------------------------------------------------------------------------


def test_standard_log_is_parsed_into_turns_with_sides() -> None:
    log = log_view(FIXTURE / "battle-1")
    assert log["source"] == "battle_log.txt" and log["format"] == "standard" and log["raw"] == ""
    assert log["header"]["lead_observed"] == "Hippowdon" and log["header"]["outcome"] == "win"
    assert [t["turn"] for t in log["turns"]][:3] == [1, 2, 3]
    first = log["turns"][0]["lines"]
    assert first[0] == {"kind": "event", "category": "", "text": "sent out Meganium!", "side": "theirs"}
    assert first[1]["side"] == "ours" and first[1]["text"] == "Go! Hippowdon!"
    assert any(x["category"] == "Mega Evolution" and x["side"] == "theirs" for x in first)
    assert any(x["kind"] == "action" for x in first)


def test_plain_and_raw_logs(tmp_path: Path) -> None:
    assert log_view(None)["turns"] == [] and log_view(tmp_path / "nowhere")["source"] is None
    (tmp_path / "log.txt").write_text(
        "Turn1:\nGo! Garchomp!\nThe opposing Raichu used Fake Out!\n\nTurn2:\nIt started to rain!\n", encoding="utf-8"
    )
    log = log_view(tmp_path)
    assert log["source"] == "log.txt" and log["format"] == "plain" and [t["turn"] for t in log["turns"]] == [1, 2]
    assert [x["side"] for x in log["turns"][0]["lines"]] == ["ours", "theirs"]
    (tmp_path / "log.txt").write_text("something else entirely\n", encoding="utf-8")
    raw = log_view(tmp_path)
    assert raw["format"] == "raw" and raw["turns"] == [] and raw["raw"].strip() == "something else entirely"
    assert parse("") == {"format": None, "header": {}, "turns": [], "notes": [], "raw": ""}
    assert side_of("Fainted", "Garchomp fainted!", set(), set()) == "ours"


def test_log_follows_the_battle_shown(run: Path) -> None:
    reader = RunReader(run)
    assert reader.state()["log"]["header"]["battle_number"] == "3"
    assert reader.state(battle=1)["log"]["header"]["battle_number"] == "1"
    (run / "battle-3" / "battle_log.txt").unlink()
    assert reader.state()["log"]["source"] is None


# The page -------------------------------------------------------------------------------------------


def test_every_script_of_the_page_is_served() -> None:
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    for path in ASSETS:
        assert (STATIC / path.lstrip("/")).is_file() and path in page
    assert "guess" not in page.lower() and "assumed" not in page.lower()


def test_the_page_reads_the_belief_and_the_new_badge() -> None:
    panels = (STATIC / "panels.js").read_text(encoding="utf-8")
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    style = (STATIC / "style.css").read_text(encoding="utf-8")
    matrix = (STATIC / "matrix.js").read_text(encoding="utf-8")
    for marker in ("m.belief", "unseen_belief", "is-believed", "brought", "belief-key", "state.legacy"):
        assert marker in panels
    assert "player:" in app and '.badge[data-degrade="player"]' in style and ".chip.is-believed" in style
    assert "records carry no matrix" in matrix and "state.legacy" in matrix
    for label in ('"SCORE"', "col_legal", "col_share", "mxLookGrid"):
        assert label in matrix

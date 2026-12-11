"""`pcsa watch` on a same-turn retry CG answered with its earlier answer (`notes.cg.repeated`, no search, cg_ms 0:
run 20261204-162114 battle-4 decision 10, after decision 9 of turn 6): the page shows the earlier decision's
matrix and says so, checked on the real scored replies of tests/fixtures/watch_scorer_run."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from pcsa.common import paths
from pcsa.run.watch import RunReader
from pcsa.run.watch_decisions import notes_view

FIXTURE = paths.repo_root() / "tests" / "fixtures" / "watch_scorer_run"
SCRIPT = paths.repo_root() / "src" / "pcsa" / "run" / "static" / "matrix.js"


def repeat_of(decisions: Path, seq: int, turn: int | None = None) -> dict:
    """A record as pcsa wrote decision 10 of the run above: CG's notes of decision `seq` without search or view,
    `repeated` set and cg_ms 0, one sequence after the newest."""
    record = json.loads(next(decisions.glob(f"{seq:04d}-*.json")).read_text(encoding="utf-8"))
    newest = max(int(p.name[:4]) for p in decisions.glob("*.json")) + 1
    cg = {k: v for k, v in record["notes"]["cg"].items() if k not in ("search", "view")}
    record["notes"] = {**record["notes"], "cg_ms": 0.0, "cg": {**cg, "repeated": True}}
    record.update(sequence=newest, request_id=newest, same_turn=True, turn=record["turn"] if turn is None else turn)
    (decisions / f"{newest:04d}-{record['kind']}.json").write_text(json.dumps(record), encoding="utf-8")
    return record


@pytest.fixture
def run(tmp_path: Path) -> Path:
    return Path(shutil.copytree(FIXTURE, tmp_path / "20261204-162114-run"))


def test_a_repeated_answer_is_marked_again_and_has_no_matrix_of_its_own(run: Path) -> None:
    record = repeat_of(run / "battle-1" / "decisions", 6)
    view = notes_view(record["notes"], None, record)
    assert view is not None and view["matrix"] is None and view["again"] == {"sequence": None}
    assert view["fallback"] is False and view["unsearched"] is None
    searched = json.loads(next((run / "battle-1" / "decisions").glob("0006-*.json")).read_text(encoding="utf-8"))
    assert notes_view(searched["notes"], None, searched)["again"] is None  # type: ignore[index]
    assert notes_view({"rule": "attack"})["again"] is None  # type: ignore[index]


def test_the_page_shows_the_earlier_decisions_matrix_of_the_same_turn(run: Path) -> None:
    earlier = RunReader(run).state()["decision"]["notes"]
    repeat_of(run / "battle-1" / "decisions", 6)
    notes = RunReader(run).state()["decision"]["notes"]
    assert notes["again"] == {"sequence": 6}
    assert notes["matrix"] == earlier["matrix"] and notes["v"] == earlier["v"]
    assert notes["ms"] is None  # no search ran for this one


def test_no_earlier_decision_of_the_turn_leaves_the_text_only(run: Path) -> None:
    repeat_of(run / "battle-1" / "decisions", 6, turn=7)  # decision 6 is of turn 6: not the answer repeated
    notes = RunReader(run).state()["decision"]["notes"]
    assert notes["again"] == {"sequence": None} and notes["matrix"] is None


def test_the_page_says_the_earlier_answer_was_played() -> None:
    script = SCRIPT.read_text(encoding="utf-8")
    assert "Same turn again: Champions Gym's earlier answer was played" in script
    assert "n.again" in script and "matrix of decision #" in script

"""The rank before a run's first battle carried from the previous run's last read (run 20261204-172904-run began on
team selection right after 20261204-171101-run tapped Continue Battling; battle 1 logged own_rank_before: unknown)."""

from __future__ import annotations

import json
import os
from pathlib import Path

from pcsa.common.clock import FakeClock
from pcsa.common.config import Config
from pcsa.common.types import Screen
from pcsa.live.fake import Step
from pcsa.live.play import session_builder
from pcsa.live.rank_carry import previous_run_rank
from pcsa.run.battle_state import RunState
from tests import configs
from tests.live.session_harness import TEAM_FIELDS, run_script

CARRY_WITHIN_S = configs.section("run").rank_carry_s

SHOWN = {"tier": "Ultra Ball", "rank": 4, "placement": None, "rating": None}


def previous_run(root: Path, *, played: int = 3, pending: int | None = None, rank_after: dict | None = SHOWN,
                 history: list | None = None) -> Path:  # fmt: skip
    """A finished run's folder as 20261204-171101-run left it: its last battle's rank_after read on options."""
    run = root / "20261204-171101-run"
    run.mkdir(parents=True)
    state = {"played": played, "pending_battle": pending, "rank_history": history or []}
    (run / "state.json").write_text(json.dumps(state), encoding="utf-8")
    (run / "events.jsonl").write_text("{}\n", encoding="utf-8")
    if played:
        (run / f"battle-{played}").mkdir()
        battle = {"index": played, "rank_after": rank_after}
        (run / f"battle-{played}" / "battle.json").write_text(json.dumps(battle), encoding="utf-8")
    return run


def test_the_previous_runs_last_rank_after_is_carried(tmp_path: Path) -> None:
    previous = previous_run(tmp_path)
    found = previous_run_rank(tmp_path / "20261204-172904-run", CARRY_WITHIN_S)
    assert found == (SHOWN, previous)


def test_a_run_that_played_nothing_carries_its_latest_read(tmp_path: Path) -> None:
    previous_run(tmp_path, played=0, history=[{"screen": "options", "battle": None, **SHOWN}])
    assert previous_run_rank(tmp_path / "now", CARRY_WITHIN_S)[0] == SHOWN  # type: ignore[index]


def test_nothing_is_carried_without_a_rank_the_game_showed_since_the_last_battle(tmp_path: Path) -> None:
    assert previous_run_rank(tmp_path / "now", CARRY_WITHIN_S) is None  # no previous run
    previous_run(tmp_path / "pending", pending=4)  # a battle started after the read
    assert previous_run_rank(tmp_path / "pending" / "now", CARRY_WITHIN_S) is None
    previous_run(tmp_path / "unread", rank_after=None)  # no rank read after the last battle
    assert previous_run_rank(tmp_path / "unread" / "now", CARRY_WITHIN_S) is None
    previous_run(tmp_path / "empty", rank_after={"tier": None, "rank": None})
    assert previous_run_rank(tmp_path / "empty" / "now", CARRY_WITHIN_S) is None
    old = previous_run(tmp_path / "old")
    stale = (old / "state.json").stat().st_mtime - CARRY_WITHIN_S - 60
    for name in ("state.json", "events.jsonl"):
        os.utime(old / name, (stale, stale))
    assert previous_run_rank(tmp_path / "old" / "now", CARRY_WITHIN_S) is None  # a battle could have been played since


def test_a_run_starting_on_team_selection_logs_the_carried_rank_before(
    config: Config, tmp_path: Path, monkeypatch
) -> None:
    previous_run(tmp_path)
    steps = [
        Step(Screen.TEAM_SELECT, TEAM_FIELDS, accept=("team_rows", "team_done"), advance_on=("team_done",)),
        Step(Screen.TRANSITION, after_s=2),
        Step(Screen.ACTION, {"active_name": "Garchomp"}, accept=("fight",)),
        Step(Screen.WAIT, after_s=4),
        Step(Screen.RESULT, {"outcome": "win"}, after_s=2),
        Step(Screen.OPTIONS, {"own_rank": SHOWN}, accept=("continue_battling",)),
        Step(Screen.LOBBY, {"team_label": "Team 1"}),
    ]
    played = run_script(config, steps, tmp_path, monkeypatch)
    battle = played.battle(1)
    assert battle["rank_before"] == SHOWN and battle["rank_after"]["rank"] == 4
    text = (played.recorder.dir / "battle-1" / "battle_log.txt").read_text(encoding="utf-8")
    assert "own_rank_before: tier=Ultra Ball; rank=4; placement=unknown; rating=unknown" in text
    assert any(e["event"] == "rank_from_previous_run" for e in played.events())
    assert played.state.rank_history[0]["screen"] == "previous_run"


def test_a_rank_read_on_the_start_screen_wins_over_the_previous_run(
    config: Config, tmp_path: Path, monkeypatch
) -> None:
    previous_run(tmp_path, rank_after={**SHOWN, "rank": 3})
    lobby = Step(Screen.LOBBY, {"team_label": "Team 1", "own_rank": SHOWN}, accept=("begin_matchmaking",))
    steps = [
        lobby,
        Step(Screen.MATCHMAKING, after_s=3),
        Step(Screen.TEAM_SELECT, TEAM_FIELDS, accept=("team_rows", "team_done"), advance_on=("team_done",)),
        Step(Screen.TRANSITION, after_s=2),
        Step(Screen.ACTION, {"active_name": "Garchomp"}, accept=("fight",)),
        Step(Screen.WAIT, after_s=4),
        Step(Screen.RESULT, {"outcome": "win"}, after_s=2),
        Step(Screen.OPTIONS, {"own_rank": SHOWN}, accept=("continue_battling",)),
        Step(Screen.LOBBY, {"team_label": "Team 1"}),
    ]
    played = run_script(config, steps, tmp_path, monkeypatch)
    assert played.battle(1)["rank_before"]["rank"] == 4
    assert not any(e["event"] == "rank_from_previous_run" for e in played.events())


def test_a_restarted_session_keeps_the_rank_read_before_the_restart(config: Config, tmp_path: Path) -> None:
    state = RunState(tmp_path, 1, 2, False, 7)
    build = session_builder(config, object(), object(), object(), FakeClock(0.0), turns=object())  # type: ignore[arg-type]
    first = build(state)
    first.latest_rank = dict(SHOWN)
    assert build(state).latest_rank == SHOWN

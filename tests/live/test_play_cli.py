"""`pcsa run` arguments, the decide.player key, OwnTeam from the sheet, the supervisor's restart bound."""

from __future__ import annotations

import json

import pytest

from pcsa.battle.teams import team_from_record
from pcsa.cli import build_parser as parser
from pcsa.common.clock import FakeClock
from pcsa.common.config import Config, load_config
from pcsa.common.errors import ConfigError, Recoverable
from pcsa.live.supervisor import supervise
from pcsa.live.team_read import own_team
from pcsa.run.battle_state import RunState
from tests import configs
from tests.conftest import REPO
from tests.live.session_harness import TEAM

RUN = configs.section("run", max_restarts_per_hour=3)


def test_play_and_check_parse() -> None:
    args = parser().parse_args(["run", "--set", "run.battles=3", "--set", "decide.player=first"])
    assert (args.command, args.set, args.resume) == ("run", ["run.battles=3", "decide.player=first"], None)
    assert parser().parse_args(["check"]).command == "check"
    with pytest.raises(SystemExit):
        parser().parse_args(["run", "--battles", "2"])  # every setting comes from agent.yaml


def test_decide_player_is_cg_in_the_shipped_config_and_rejects_others(config: Config) -> None:
    assert config.agent.decide.player == "cg" and config.agent.cg.command is not None
    path = REPO / "config" / "agent.yaml"
    assert load_config(path, ["decide.player=first"], environ={}).agent.decide.player == "first"
    assert load_config(path, ["decide.player=first", "cg.command=null"], environ={}).agent.cg.command is None
    with pytest.raises(ConfigError, match="cg.command"):  # cg needs a way to reach CG
        load_config(path, ["cg.command=null"], environ={})
    with pytest.raises(ConfigError):
        load_config(path, ["decide.player=neural"], environ={})


def test_the_shipped_cg_command_has_no_machine_paths(config: Config) -> None:
    command = config.agent.cg.command or []
    assert command == ["{python}", "-m", "pcsa.cg.serve"] and config.agent.cg.python_path == []
    args = json.dumps(config.agent.cg.player_args or {})  # lookahead's files and its scorer's checkpoint
    assert not any(":/" in part or ":\\" in part for part in [*command, args])


def test_own_team_lists_the_unread_fields() -> None:
    team = own_team(team_from_record(TEAM), picks=[2, 0, 1])
    assert team.names[0] == "Garchomp" and team.brought() == ("Corviknight", "Garchomp", "Primarina")
    assert "Garchomp.ability" in team.unread and "Garchomp.move1" in team.unread  # move row 1, 0-based
    assert "Garchomp.move0" not in team.unread and team.export.startswith("Garchomp")
    bare = own_team(None, ("A", None, "C", "D", "E", "F"))
    assert bare.export == "" and bare.names[1] == "row2" and bare.unread == ("team",)


def test_a_run_is_done_once_a_rating_read_reaches_stop_rating(tmp_path) -> None:
    """run.stop_rating (owner, 5 Dec 2026: 1850): the lobby's done check ends the run before the next battle."""
    state = RunState(tmp_path, 100, 115, False, 1, stop_rating=1850.0)
    state.rank_history += [{"rating": 1849.9}, {"rating": None}]  # a frame that missed the rating keeps the last one
    assert not state.done() and state.latest_rating() == 1849.9
    state.rank_history.append({"rating": 1850.2})
    assert state.rating_reached() and state.done()
    state.save()
    resumed = RunState.load(tmp_path)
    assert resumed is not None and resumed.stop_rating == 1850.0 and resumed.done()
    off = RunState(tmp_path, 100, 115, False, 1)  # no stop_rating (an older state.json): never by rating
    off.rank_history.append({"rating": 9999})
    assert not off.done()
    assert supervise(resumed, lambda s: None, FakeClock(0.0), RUN) == "completed"  # type: ignore[arg-type,return-value]


def test_supervisor_stops_after_too_many_restarts(tmp_path) -> None:
    clock = FakeClock(0.0)
    state = RunState(tmp_path, 1, 2, False, 1)

    class Failing:
        def run(self) -> None:
            raise Recoverable("boom")

    assert supervise(state, lambda s: Failing(), clock, RUN) == "too_many_restarts"  # type: ignore[arg-type]
    assert state.restarts == 3

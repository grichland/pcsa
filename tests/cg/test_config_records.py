"""The shipped cg config resolved at start-up ({python}, lookahead's files from the repo root), other players left
alone, and the preview's CG notes split for team_preview.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from pcsa.cg import startup
from pcsa.common.errors import ConfigError
from pcsa.common.paths import repo_root
from pcsa.live.decision_record import preview_cg
from tests import configs


def _player_args(cfg) -> dict:
    line = startup.command_line(cfg)
    return json.loads(line[line.index("--player-args") + 1])


def test_the_shipped_command_resolves_to_this_python_and_lookaheads_files() -> None:
    done = startup.resolved(configs.shipped().agent.cg)
    line = startup.command_line(done)
    assert line[0] == sys.executable and line[1:5] == ["-m", "pcsa.cg.serve", "--player", done.player]
    args = _player_args(done)
    assert "builds" not in args  # Champions Gym's own pool is the table from 0.9.0.dev15 (the owner, 7 Dec 2026)
    for key in ("brings",):
        want = (repo_root() / configs.shipped().agent.cg.player_args[key]).resolve()  # type: ignore[index]
        assert Path(args[key]) == want and want.is_file()
    assert done.env == {}


def test_resolving_leaves_other_players_alone() -> None:
    plain = configs.cg_config(command=["{python}", "-m", "pcsa.cg.serve"], player="tower")
    assert startup.command_line(startup.resolved(plain)) == [sys.executable, "-m", "pcsa.cg.serve", "--player", "tower"]
    absolute = str(Path(sys.executable).parent / "x.pt")
    given = configs.cg_config(command=["py"], player="x:y", player_args={"checkpoint": absolute})
    assert _player_args(startup.resolved(given)) == {"checkpoint": absolute}
    inprocess = configs.cg_config(transport="inprocess", entry="a.b:C", player="tower")
    assert startup.resolved(inprocess) == inprocess
    assert startup.session_args(inprocess) == {"player": "tower"}


def test_the_player_is_set_in_one_place() -> None:
    with pytest.raises(ConfigError, match="cg.player"):
        configs.shipped("cg.command=[py, --player, tower]")
    with pytest.raises(ConfigError, match="cg.player"):
        configs.shipped("cg.transport=inprocess", "cg.entry=a.b:C", "cg.env={}", "cg.args={player: tower}")
    with pytest.raises(ConfigError, match="cg.search"):
        configs.shipped("cg.search={enabled: false}")  # an unknown key


def test_the_preview_notes_split() -> None:
    cg = {"anomalies": 0, "view": {}, "search": {}}
    rest, found = preview_cg({"cg_ms": 47.0, "cg": cg})
    assert rest == {"cg_ms": 47.0} and found is cg
    assert preview_cg({"cached": True}) == ({"cached": True}, None)

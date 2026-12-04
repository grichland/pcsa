"""lookahead's files (tools/lookahead_files.py): the committed files are what the tool writes from the committed
sources, Champions Gym reads them, and a live Session given them draws the opposing builds from the builds file and
weighs its worlds by the bring rates. Skipped when champions_gym (the installed wheel) is not importable."""

from __future__ import annotations

import importlib.util
import json
from itertools import combinations
from math import prod
from pathlib import Path

import pytest

cg = pytest.importorskip("champions_gym")

from champions_gym.live import Session  # noqa: E402

from pcsa.cg import startup  # noqa: E402
from pcsa.cg.stream import Stream  # noqa: E402
from pcsa.common.config import load_config  # noqa: E402
from pcsa.common.paths import repo_root  # noqa: E402
from tests.cg.helpers import PREVIEW, START, TAG, TURN1, request  # noqa: E402

SETS = repo_root() / "assets" / "sets"
BUILDS, BRINGS = SETS / "lookahead_builds.json", SETS / "lookahead_brings.json"
STATS = ("hp", "atk", "def", "spa", "spd", "spe")
FILES = {"builds": BUILDS.as_posix(), "brings": BRINGS.as_posix()}


def _tool():
    spec = importlib.util.spec_from_file_location("lookahead_files", repo_root() / "tools" / "lookahead_files.py")
    assert spec is not None and spec.loader is not None
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


def _first_turn(player: str, player_args: dict | None) -> dict:
    """notes.search of the player's answer at turn 1, their lead out."""
    session = Session(player=player, player_args=player_args)
    stream = Stream(TAG)
    for message in stream.preview(START, None):
        session.handle(message)
    r0 = request(0, TURN1)
    reply = [session.handle(message) for message in stream.decision(r0, r0.live)][-1]
    assert reply is not None
    return reply["notes"]["search"]


def test_the_committed_files_are_what_the_tool_writes() -> None:
    builds, brings, _ = _tool().produce()
    assert BUILDS.read_text(encoding="utf-8") == builds, "run: python tools/lookahead_files.py"
    assert BRINGS.read_text(encoding="utf-8") == brings, "run: python tools/lookahead_files.py"


def test_champions_gym_reads_both_files_and_refuses_an_unknown_species(tmp_path: Path) -> None:
    cg.builtin_player(f"lookahead@depth=2,builds={FILES['builds']},brings={FILES['brings']}")
    bad = tmp_path / "brings.json"
    bad.write_text('{"notaspecies": 0.5}', encoding="utf-8")
    with pytest.raises(cg.CGError, match="unknown species"):
        cg.builtin_player(f"lookahead@depth=2,brings={bad.as_posix()}")


def test_a_session_draws_their_builds_from_the_file_and_weighs_the_worlds_by_bring_rates() -> None:
    search = _first_turn("lookahead@depth=2", FILES)
    table = json.loads(BUILDS.read_text(encoding="utf-8"))
    known = {sp: [(s["item"], s["ability"], s["nature"], [s["evs"][k] for k in STATS], sorted(s["moves"]))
                  for s in sets] for sp, sets in table.items()}  # fmt: skip
    assert all(sp in known for sp in PREVIEW)
    for world in search["worlds"]:
        for mon in world["three"]:
            build = (mon["item"], mon["ability"], mon["nature"], mon["points"], sorted(mon["moves"]))
            assert mon["given"] is False and build in known[mon["mon"]], mon
    # only their lead is out: one world per choice of two of the other five, weighed by the rates
    rate = json.loads(BRINGS.read_text(encoding="utf-8"))
    unseen = range(1, 6)
    weight = {(0, *two): prod(rate[PREVIEW[i]] if i in two else 1 - rate[PREVIEW[i]] for i in unseen)
              for two in combinations(unseen, 2)}  # fmt: skip
    total = sum(weight.values())
    got = {tuple(int(c) for c in w["id"].split("-")[0][1:]): w["weight"] for w in search["worlds"]}
    assert search["world_count"] == 10 and set(got) == set(weight)
    assert all(got[t] == pytest.approx(weight[t] / total, rel=1e-6) for t in weight)
    plain = _first_turn("lookahead@depth=2", {"builds": FILES["builds"]})
    assert [w["weight"] for w in plain["worlds"]] == pytest.approx([0.1] * 10)


def test_the_tower_config_player_starts_in_a_session() -> None:
    """The shipped player, the network scoring a one-turn search in every world."""
    cfg = startup.resolved(load_config(repo_root() / "config" / "tower.yaml", environ={}).agent.cg)
    assert cfg.player is not None
    search = _first_turn(cfg.player, cfg.player_args)
    assert search["depth"] == 1 and search["world_count"] == 10 and "closed" in search
    assert search["answered_by"] == "scorer" and search["scorer"]["positions"] > 0
    assert all(len(w["odds"]) == len(w["theirs"]) == len(w["opp_actions"]) for w in search["worlds"])

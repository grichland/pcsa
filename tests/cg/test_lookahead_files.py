"""lookahead's brings file (tools/lookahead_files.py): the committed file is what the tool writes from the committed
rates, Champions Gym reads it, and a live Session given it weighs its worlds by the bring rates and draws the
opposing builds from Champions Gym's own pool (its shipped teams.json). Skipped when champions_gym (the installed
wheel) is not importable."""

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
from tests import configs  # noqa: E402
from tests.cg.helpers import PREVIEW, START, TAG, TURN1, request  # noqa: E402

BRINGS = repo_root() / "assets" / "sets" / "lookahead_brings.json"
BUILDS = repo_root() / "assets" / "sets" / "lookahead_builds.json"
STATS = ("hp", "atk", "def", "spa", "spd", "spe")


def _tool():
    spec = importlib.util.spec_from_file_location("lookahead_files", repo_root() / "tools" / "lookahead_files.py")
    assert spec is not None and spec.loader is not None
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


def _id(text: str) -> str:
    return "".join(c for c in text.lower() if c.isalnum())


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
    brings, _ = _tool().produce()
    assert BRINGS.read_text(encoding="utf-8") == brings, "run: python tools/lookahead_files.py"
    builds, _ = _tool().produce_builds()
    assert BUILDS.read_text(encoding="utf-8") == builds, "run: python tools/lookahead_files.py"


def test_a_live_sighting_outweighs_the_pool_and_an_incomplete_one_is_completed_from_it() -> None:
    tool = _tool()
    pool_set = {"species": "Glimmora", "item": "Glimmoranite", "ability": "Toxic Debris", "nature": "Modest",
                "evs": dict(zip(STATS, (1, 0, 0, 32, 1, 32), strict=True)),
                "moves": ["Sludge Wave", "Spiky Shield", "Earth Power", "Power Gem"], "level": 50, "gender": "M"}  # fmt: skip
    seen = {"species": {"glimmora": [{"species": "Glimmora", "count": 1, "item": "Focus Sash", "moves": ["Toxic Spikes"]}]}}
    table, dropped = tool.builds_table([[pool_set] * 6], seen, weight=10)
    assert not dropped
    top, rest = table["Glimmora"]
    assert top["item"] == "Focus Sash" and top["count"] == 10 and top["moves"][0] == "Toxic Spikes" and len(top["moves"]) == 4
    assert top["ability"] == "Toxic Debris" and rest["count"] == 6
    cg.builtin_player(f"lookahead@depth=2,builds={BUILDS.as_posix()}")


def test_champions_gym_reads_the_file_and_refuses_an_unknown_species(tmp_path: Path) -> None:
    cg.builtin_player(f"lookahead@depth=2,brings={BRINGS.as_posix()}")
    bad = tmp_path / "brings.json"
    bad.write_text('{"notaspecies": 0.5}', encoding="utf-8")
    with pytest.raises(cg.CGError, match="unknown species"):
        cg.builtin_player(f"lookahead@depth=2,brings={bad.as_posix()}")


def test_a_session_draws_their_builds_from_cgs_pool_and_weighs_the_worlds_by_bring_rates() -> None:
    search = _first_turn("lookahead@depth=2", {"brings": BRINGS.as_posix()})
    pool = json.loads(Path(cg.TEAMS).read_text(encoding="utf-8"))
    known: dict[str, list] = {}
    for team in pool:
        for s in team["team"] if isinstance(team, dict) else team:  # CG 0.9.0.dev11: dated team objects too
            build = (_id(s["item"]), _id(s["ability"]), _id(s["nature"]), [s["evs"][k] for k in STATS],
                     sorted(_id(m) for m in s["moves"]))  # fmt: skip
            known.setdefault(_id(s["species"]), []).append(build)
    for world in search["worlds"]:
        for mon in world["three"]:
            build = (mon["item"], mon["ability"], mon["nature"], mon["points"], sorted(mon["moves"]))
            assert mon["given"] is False and build in known.get(mon["mon"], []), mon
    # only their lead is out: one world per choice of two of the other five, weighed by the rates
    rate = json.loads(BRINGS.read_text(encoding="utf-8"))
    unseen = range(1, 6)
    weight = {(0, *two): prod(rate[PREVIEW[i]] if i in two else 1 - rate[PREVIEW[i]] for i in unseen)
              for two in combinations(unseen, 2)}  # fmt: skip
    total = sum(weight.values())
    got = {tuple(int(c) for c in w["id"].split("-")[0][1:]): w["weight"] for w in search["worlds"]}
    assert search["world_count"] == 10 and set(got) == set(weight)
    assert all(got[t] == pytest.approx(weight[t] / total, rel=1e-6) for t in weight)
    plain = _first_turn("lookahead@depth=2", None)
    assert [w["weight"] for w in plain["worlds"]] == pytest.approx([0.1] * 10)


def test_the_shipped_player_starts_in_a_session() -> None:
    """The shipped player, the network scoring a three-turn search in every world (on the CPU here: tests hide the GPU)."""
    cfg = configs.on_cpu(startup.resolved(load_config(repo_root() / "config" / "agent.yaml", environ={}).agent.cg))
    assert cfg.player is not None
    search = _first_turn(cfg.player, cfg.player_args)
    assert search["depth"] == 3 and search["world_count"] == 24 and "closed" in search
    assert search["answered_by"] == "scorer" and search["scorer"]["positions"] > 0
    assert all(len(w["odds"]) == len(w["theirs"]) == len(w["opp_actions"]) for w in search["worlds"])

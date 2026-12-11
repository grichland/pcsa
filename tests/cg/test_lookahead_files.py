"""lookahead's brings and builds files (tools/lookahead_files.py): the committed files are what the tool writes,
Champions Gym reads them, and a live Session given the brings file weighs its worlds by the bring rates and draws
the opposing builds from Champions Gym's own pool (its shipped teams.json). Skipped when champions_gym (the
installed wheel) is not importable."""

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


def test_champions_gym_reads_the_files_and_refuses_an_unknown_species(tmp_path: Path) -> None:
    cg.builtin_player(f"lookahead@depth=2,brings={BRINGS.as_posix()}")
    cg.builtin_player(f"lookahead@depth=2,builds={BUILDS.as_posix()}")
    bad = tmp_path / "brings.json"
    bad.write_text('{"notaspecies": 0.5}', encoding="utf-8")
    with pytest.raises(cg.CGError, match="unknown species"):
        cg.builtin_player(f"lookahead@depth=2,brings={bad.as_posix()}")


def test_a_session_draws_their_builds_from_cgs_pool_and_weighs_the_worlds_by_bring_rates() -> None:
    # theirmega=1: the bring rates alone (CG 0.9.0.dev14 weighs worlds by their Mega Stone holders too, below)
    search = _first_turn("lookahead@depth=2,theirmega=1", {"brings": BRINGS.as_posix()})
    pool = json.loads(Path(cg.TEAMS).read_text(encoding="utf-8"))
    known: dict[str, list] = {}
    for team in pool:
        for member in team["team"] if isinstance(team, dict) else team:  # CG 0.9.0.dev11: dated team objects too
            for s in member.get("builds") or [member]:  # 0.9.0.dev15: a ladder member's build alternatives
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
    plain = _first_turn("lookahead@depth=2,theirmega=1", None)
    assert [w["weight"] for w in plain["worlds"]] == pytest.approx([0.1] * 10)
    # the default (request P, theirmega=0.3): a world whose three holds no or several Mega Stone holders weighs 0.3
    # times its bring-rate weight, before the weights are normalised
    mega = _first_turn("lookahead@depth=2", {"brings": BRINGS.as_posix()})
    holders = {tuple(int(c) for c in w["id"].split("-")[0][1:]): w["holders"] for w in mega["worlds"]}
    scaled = {t: weight[t] * (1.0 if holders[t] == 1 else 0.3) for t in weight}
    assert {1} < set(holders.values())  # this preview has worlds on both sides of the rule
    for w in mega["worlds"]:
        t = tuple(int(c) for c in w["id"].split("-")[0][1:])
        assert w["weight"] == pytest.approx(scaled[t] / sum(scaled.values()), rel=1e-6)


def test_the_shipped_player_starts_in_a_session() -> None:
    """The shipped player, the network scoring its search in every world (on the CPU here: tests hide the GPU), at the
    depth and worlds agent.yaml names. Champions Gym drops a level that would not fit its time or memory bound and
    names the cut: only then may the answer be shallower than asked."""
    cfg = configs.on_cpu(startup.resolved(load_config(repo_root() / "config" / "agent.yaml", environ={}).agent.cg))
    assert cfg.player is not None
    options = dict(part.split("=") for part in cfg.player.partition("@")[2].split(","))
    search = _first_turn(cfg.player, cfg.player_args)
    asked, cut = search["scorer"]["depth"], search["budget"]["cut"]
    assert asked == int(options["depth"]) and search["world_count"] == int(options["worlds"]) and "closed" in search
    assert (search["depth"] == asked) if cut is None else (1 <= search["depth"] < asked)
    assert search["answered_by"] == "scorer" and search["scorer"]["positions"] > 0
    assert all(len(w["odds"]) == len(w["theirs"]) == len(w["opp_actions"]) for w in search["worlds"])


def test_a_hand_set_bring_rate_replaces_the_counted_one(tmp_path) -> None:
    """The owner's rule of 7 Dec 2026 (assets/sets/bring_overrides.json): Blastoise and Indeedee as brought."""
    tool = _tool()
    rates = {"species": {"blastoise": {"brought_rate": 0.48}, "primarina": {"brought_rate": 0.6}}}
    (tmp_path / "opponent_preview_rates.json").write_text(json.dumps(rates), encoding="utf-8")
    assert json.loads(tool.produce(tmp_path)[0]) == {"blastoise": 0.48, "primarina": 0.6}
    rules = {"rates": {"blastoise": 0.99, "indeedee": 0.99, "notapokemon": 0.5}}
    (tmp_path / "bring_overrides.json").write_text(json.dumps(rules), encoding="utf-8")
    text, dropped = tool.produce(tmp_path)
    assert json.loads(text) == {"blastoise": 0.99, "indeedee": 0.99, "primarina": 0.6}
    assert any("notapokemon" in d for d in dropped)
    committed = json.loads(BRINGS.read_text(encoding="utf-8"))
    assert committed["blastoise"] == committed["indeedee"] == 0.99

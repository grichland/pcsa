"""A start from scratch, fixed opponent networks, every opponent weighted by how the learner fares against it, opposing
teams weighted without teams of its own, and copies finished by the game's own players."""

import copy
import json
from pathlib import Path

import numpy as np
import torch

import champions_gym as cg
import train as cli
from trainer import collect, data, league, train


def test_a_scratch_start_is_untrained_and_built_like_the_default():
    like = train.latest(cli.MODELS)
    net, ck = train.fresh(like, "cpu", seed=1)
    old, old_ck = train.load(like, "cpu")
    assert train.trained(ck) == 0 and train.trained(old_ck) > 0
    assert net.cfg == old.cfg
    assert any(not torch.equal(v, old.state_dict()[k]) for k, v in net.state_dict().items() if v.is_floating_point())
    again, _ = train.fresh(like, "cpu", seed=1)
    assert all(torch.equal(v, again.state_dict()[k]) for k, v in net.state_dict().items())


def test_fixed_networks_are_opponents_never_snapshots(tmp_path, net):
    train.save(tmp_path / "live.pt", net, None, {})
    lg = league.League(league.LeagueConfig(keep=1, fixed=(("live", str(tmp_path / "live.pt")),)), tmp_path)
    lg.load_fixed("cpu")
    lg.add(net, "snap-00000")
    lg.add(net, "snap-00010")
    assert list(lg.nets) == ["snap-00010"] and list(lg.fixed) == ["live"]
    shares = dict(lg.players())
    assert set(shares) == {"live", "snap-00010"} and abs(sum(shares.values()) - 1) < 1e-9
    d = {"sequence_of": [0, 1], "seq_actor": np.array([[0, 1], [0, 2]]), "seq_fill": np.array([0, 0]), "seq_outcome": np.array([1.0, -1.0]),
         "players": [league.LEARNER, "live", "snap-00010"]}  # fmt: skip
    assert lg.record(d, 0) == {"live": (1.0, 1), "snap-00010": (0.0, 1)}
    assert "live" in lg.state()["records"] and "live" not in lg.state()["snapshots"]


def test_focus_all_weights_every_opponent_together():
    cfg = league.LeagueConfig(focus_all=True, self_share=0.2, builtin=(("tower", 1.0), ("max_damage", 1.0)), clone="c.pt", alpha=1.5, floor=0.05)
    lg = league.League(cfg)
    lg.fixed = {"live": None}
    lg.nets = {"snap-00010": None}
    lg.records = {"tower": [0.0] * 300, "max_damage": [1.0] * 300, "live": [0.5] * 50}
    s = dict(lg.players())
    assert set(s) == {league.LEARNER, league.CLONE, "tower", "max_damage", "live", "snap-00010"}
    assert abs(s[league.LEARNER] - 0.2) < 1e-9 and abs(sum(s.values()) - 1) < 1e-9
    assert s["tower"] > s[league.CLONE] == s["live"] == s["snap-00010"] > s["max_damage"] > 0  # lost to, even, beaten
    assert abs(s["max_damage"] / s["tower"] - 0.05) < 1e-6  # the floor
    off = dict(league.League(league.LeagueConfig(builtin=(("tower", 1.0),), snapshot_share=0.5)).players())
    assert off == {"tower": 1.0}  # no snapshots yet: as before


def test_team_focus_without_teams_of_its_own():
    lg = league.League(league.LeagueConfig(team_focus=2.0, team_floor=0.1, team_prior=4.0))
    lg.teams = {0: [0.0] * 20, 1: [1.0] * 20}
    own, other = lg.team_weights(4)
    assert own == (1.0,) * 4 and other[0] > other[2] == other[3] > other[1] > 0
    assert abs(other[1] / other[0] - 0.1) < 1e-6
    own, other = lg.team_weights(4, (1.0, 1.0, 2.0, 2.0))
    assert own == (1.0, 1.0, 2.0, 2.0) and abs(other[2] / other[3] - 1) < 1e-9 and abs(other[2] / own[2] - other[3] / own[3]) < 1e-9
    assert league.League(league.LeagueConfig()).team_weights(4) is None


def test_balanced_seats_draw_the_opposing_team_by_its_weight(tmp_path, net):
    teams = league.teams_file(league.LeagueConfig())
    count = len(json.loads(Path(teams).read_text(encoding="utf-8")))
    other = (500.0,) + (1.0,) * (count - 1)  # team 0 about a quarter of the opposing draws
    cfg = collect.CollectConfig(games=48, envs=16, seed=4, threads=2, players=(("tower", 1.0),), learner=collect.MODEL, branch_per_game=0.0,
                                teams=teams, agent_weights=(1.0,) * count, team_weights=other, balanced_seats=True)  # fmt: skip
    collect.collect(cfg, tmp_path, net, "cpu", log=lambda *_: None)
    d = data.load(sorted(tmp_path.glob("shard-*.npz")))
    learner = d["players"].index(collect.MODEL)
    mine = [i for i in d["sequence_of"] if int(d["seq_actor"][i][0]) == learner and d["seq_fill"][i] == 0]
    assert {int(d["seq_seat"][i]) for i in mine} == {0, 1}
    index = np.asarray(cg.BatchEnv(teams, 2, seed=1, threads=1).team_file_index)
    theirs = index[np.asarray([int(d["seq_team"][i][1]) for i in mine])]
    assert (theirs == 0).mean() > 0.1  # uniform: under 1%


def test_copies_finished_by_the_games_own_players(tmp_path, net):
    from test_clone import _highest

    fixed = copy.deepcopy(net)
    cfg = collect.CollectConfig(games=48, envs=16, seed=6, threads=2, players=((collect.CLONE, 1.0), ("live", 1.0), ("tower", 1.0)),
                                learner=collect.MODEL, branch_per_game=1.5, finishers=((collect.MATCH, 1.0),), clone=collect.CLONE,
                                copy_slots=256, copy_batch=16, teams=league.teams_file(league.LeagueConfig()))  # fmt: skip
    info = collect.collect(cfg, tmp_path, net, "cpu", log=lambda *_: None, nets={collect.CLONE: _highest(net), "live": fixed})
    c = info["copies"]
    assert c["played"] > 0 and set(c["finished"]) == {"match:clone", "match:live", "match:tower"}
    assert sum(c["finished"].values()) == c["played"] and c["clone_actions"] > 0 and c["model_decisions"] > 0
    d = data.load(sorted(tmp_path.glob("shard-*.npz")))
    assert d["finishers"] == [collect.MATCH] and int(d["cf_ok"].sum()) > 0


def test_a_small_scratch_like_run_and_its_resume(tmp_path, net):
    train.save(tmp_path / "clone.pt", net, None, {})
    train.save(tmp_path / "live.pt", net, None, {})
    cfg = league.LeagueConfig(iterations=2, games=60, envs=16, threads=2, collectors=1, snapshot_every=1, keep=1, epochs=1, minibatch=512,
                              heuristic_per_seat=0.5, branch_per_game=1.0, finishers=((collect.MATCH, 1.0),), eval_every=0, seed=3,
                              teams="seen", builtin=(("tower", 1.0), ("max_damage", 1.0)), clone=str(tmp_path / "clone.pt"),
                              fixed=(("live", str(tmp_path / "live.pt")),), focus_all=True, team_focus=1.5, lr=3e-3, lr_end=3e-6,
                              lr_decay_iterations=500)  # fmt: skip
    hist = league.run(copy.deepcopy(net), cfg, tmp_path / "run", tmp_path / "data", "cpu", log=lambda *_: None)
    for h in hist:
        assert {"tower", "max_damage", "live", league.CLONE} <= set(h["results"]) and abs(sum(h["shares"].values()) - 1) < 0.01
        assert h["true_rows"] > 0 and h["optimizer_steps"] > 0 and h["teams"]["teams_met"] > 0
        assert h["copies"]["played"] > 0 and all(k.startswith("match:") for k in h["copies"]["finished"])
    state = json.loads((tmp_path / "run" / "league.json").read_text())
    assert state["snapshots"] == ["snap-00002"] and "live" in state["records"] and state["teams"]
    more = league.run(copy.deepcopy(net), league.LeagueConfig(**{**cfg.__dict__, "iterations": 3, "collectors": 2}), tmp_path / "run",
                      tmp_path / "data", "cpu", log=lambda *_: None, resume=True)  # fmt: skip
    assert [h["iteration"] for h in more] == [3] and "live" in more[0]["results"] and more[0]["copies"]["finished"]

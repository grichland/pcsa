"""The league: returns, heuristic rows, a tiny run of snapshots only and its resume, a mixed run."""

import copy
import json

import numpy as np
import pytest
import torch

import champions_gym as cg
from trainer import league


def _toy(values, outcome):
    n = len(values)
    return {"kind": torch.zeros(n), "value_pred": torch.tensor(values, dtype=torch.float32), "sequences": [np.arange(n)], "sequence_of": [0],
            "seq_fill": np.array([0]), "seq_actor": np.array([[0, 1]]), "seq_outcome": np.array([outcome], np.float32)}  # fmt: skip


def test_returns_are_the_outcome_or_the_next_value():
    d = _toy([0.2, -0.1, 0.4], 1.0)
    league.returns(d, 0, 1.0, 1.0)  # lam 1: every row's target is the outcome
    assert torch.allclose(d["target"], torch.ones(3)) and torch.allclose(d["advantage"], torch.tensor([0.8, 1.1, 0.6]))
    d = _toy([0.2, -0.1, 0.4], -1.0)
    league.returns(d, 0, 1.0, 0.0)  # lam 0: the next row's value, the outcome at the end
    assert torch.allclose(d["target"], torch.tensor([-0.1, 0.4, -1.0])) and bool((d["valid"] == 1).all())
    d = _toy([0.2, -0.1, 0.4], 1.0)
    league.returns(d, 1, 1.0, 1.0)  # another player's rows are not trained on
    assert float(d["valid"].sum()) == 0


def test_the_rate_falls_in_a_straight_line():
    cfg = league.LeagueConfig(lr=1e-4, lr_end=5e-5, lr_decay_start=40, lr_decay_iterations=50)
    assert league.rate_at(cfg, 40) == 1e-4 and abs(league.rate_at(cfg, 41) - 9.9e-5) < 1e-12
    assert abs(league.rate_at(cfg, 65) - 7.5e-5) < 1e-12
    assert abs(league.rate_at(cfg, 90) - 5e-5) < 1e-12 and abs(league.rate_at(cfg, 100) - 5e-5) < 1e-12
    assert league.rate_at(league.LeagueConfig(lr=1e-4), 80) == 1e-4  # no end rate: no decay


def test_the_rate_warms_up_then_falls():
    cfg = league.LeagueConfig(lr=3e-3, lr_end=3e-6, lr_warmup_iterations=5, lr_warmup_start=3e-4, lr_decay_start=5, lr_decay_iterations=495)
    assert abs(league.rate_at(cfg, 1) - 3e-4) < 1e-15 and abs(league.rate_at(cfg, 3) - 1.65e-3) < 1e-12
    assert abs(league.rate_at(cfg, 5) - 3e-3) < 1e-15 and abs(league.rate_at(cfg, 6) - (3e-3 - (3e-3 - 3e-6) / 495)) < 1e-12
    assert abs(league.rate_at(cfg, 250) - (3e-3 + (3e-6 - 3e-3) * 245 / 495)) < 1e-12 and abs(league.rate_at(cfg, 500) - 3e-6) < 1e-15


def test_training_plays_the_ladder_teams_alone_by_default(monkeypatch, tmp_path):
    cfg = league.LeagueConfig()
    assert league.teams_file(cfg) == str(league.LADDER_TEAMS) and league.team_weights(cfg) is None
    ladder = json.loads(league.LADDER_TEAMS.read_text(encoding="utf-8"))
    assert len(ladder) >= 144 and all(t["source"] == "pcsa-ladder" for t in ladder)
    env = cg.BatchEnv(league.teams_file(cfg), 64, seed=1, threads=2)  # the gym takes dated teams as they are
    assert set(np.asarray(env.team_file_index)[np.asarray(env.team_ids())].ravel()) <= set(range(len(ladder)))
    monkeypatch.setattr(league, "LADDER_TEAMS", tmp_path / "missing.json")
    with pytest.raises(FileNotFoundError):  # never the pool in its place
        league.teams_file(cfg)


def test_seen_share_weights_the_ladder_teams():
    assert league.team_weights(league.LeagueConfig(teams="seen")) is None  # 0: uniform
    every = json.loads(league.SEEN_TEAMS.read_text(encoding="utf-8"))
    k = len(json.loads(league.LADDER_TEAMS.read_text(encoding="utf-8")))
    w = np.asarray(league.team_weights(league.LeagueConfig(teams="seen", seen_share=0.5)))
    assert len(w) == len(every) and abs(w.sum() - 1) < 1e-9 and abs(w[-k:].sum() - 0.5) < 1e-9
    env = cg.BatchEnv(str(league.SEEN_TEAMS), 2000, seed=1, threads=2, team_weights=list(w))
    drawn = np.asarray(env.team_file_index)[np.asarray(env.team_ids())]
    assert abs((drawn >= len(every) - k).mean() - 0.5) < 0.05  # uniform draws: about 0.055
    bad = (league.LeagueConfig(teams="pool", seen_share=0.5), league.LeagueConfig(seen_share=0.5), league.LeagueConfig(teams="seen", seen_share=1.0))
    for bad in bad:
        with pytest.raises(ValueError):
            league.team_weights(bad)


def test_a_small_run_and_its_resume(tmp_path, net):
    cfg = league.LeagueConfig(iterations=2, games=40, envs=16, threads=2, collectors=1, snapshot_every=1, keep=2,
                              epochs=1, minibatch=512, heuristic_per_seat=1.5, branch_per_game=0.5, finishers=(("tower", 1.0),),
                              eval_every=0, seed=3)  # fmt: skip  # the default: the ladder teams alone
    learner = copy.deepcopy(net)
    before = copy.deepcopy(learner.state_dict())
    hist = league.run(learner, cfg, tmp_path / "run", tmp_path / "data", "cpu", log=lambda *_: None)
    assert [h["iteration"] for h in hist] == [1, 2]
    for h in hist:
        assert h["true_rows"] > 0 and h["heuristic_rows"] > 0 and h["heuristic_unmatched"] == 0
        assert h["skipped"] == 0 and h["optimizer_steps"] > 0 and np.isfinite(h["approx_kl"]) and np.isfinite(h["loss"])
        assert 0 <= h["heuristic_weight"] <= cfg.weight_max
        assert SNAPSHOTS_ONLY(h["shares"]) and sum(g for _, g in h["results"].values()) == 40
    assert any(not torch.equal(before[k], v) for k, v in learner.state_dict().items())
    state = json.loads((tmp_path / "run" / "league.json").read_text())
    assert state["iteration"] == 2 and len(state["snapshots"]) == 2 and "snap-00002" in state["snapshots"]  # keep 2
    again = copy.deepcopy(net)
    more = league.run(again, league.LeagueConfig(**{**cfg.__dict__, "iterations": 3}), tmp_path / "run", tmp_path / "data", "cpu",
                      log=lambda *_: None, resume=True)  # fmt: skip
    assert [h["iteration"] for h in more] == [3] and (tmp_path / "data" / "iter-00003").exists()
    lines = (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()
    assert [json.loads(x)["iteration"] for x in lines] == [1, 2, 3]


def test_two_collectors_side_by_side(tmp_path, net):
    cfg = league.LeagueConfig(iterations=1, games=40, envs=32, threads=1, collectors=2, self_share=0.4, snapshot_share=0.4,
                              builtin=(("tower", 1.0),), epochs=1, minibatch=512,
                              heuristic_per_seat=1.0, branch_per_game=0.5, finishers=(("tower", 0.5), (league.LEARNER, 0.5)),
                              eval_every=0, seed=5, teams="seen", seen_share=0.5)  # fmt: skip
    (h,) = league.run(copy.deepcopy(net), cfg, tmp_path / "run", tmp_path / "data", "cpu", log=lambda *_: None)
    assert h["games"] == 40 and h["true_rows"] > 0 and h["heuristic_rows"] > 0 and h["optimizer_steps"] > 0
    assert sorted(p.name for p in (tmp_path / "data" / "iter-00001").iterdir()) == ["part-0", "part-1"]
    assert sum(g for _, g in h["results"].values()) > 0
    assert league.LEARNER in h["shares"] and "tower" in h["shares"] and abs(sum(h["shares"].values()) - 1) < 0.01


def SNAPSHOTS_ONLY(shares: dict) -> bool:
    """Every opponent is a snapshot, and the shares sum to one."""
    return all(n.startswith("snap-") for n in shares) and abs(sum(shares.values()) - 1) < 0.01

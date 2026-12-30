"""Opponent groups at fixed shares, an exploiter trained in the run, the rate by training time, whole-run team
records and the weight of an unfair matchup."""

import copy
import json

import numpy as np
import torch

from trainer import league, train


def _league(**kw) -> league.League:
    lg = league.League(league.LeagueConfig(**kw))
    lg.nets = {"snap-00000": None, "snap-00010": None}
    lg.fixed = {"live": None}
    return lg


def test_groups_take_fixed_shares_and_pfsp_inside():
    lg = _league(group_focus=True, self_share=0.1, snapshot_share=0.4, exploiter="e.pt", exploiter_share=0.2, clone="c.pt", clone_share=0.1,
                 builtin=(("tower", 5.0), ("max_damage", 1.0)), alpha=1.5, floor=0.05)  # fmt: skip
    lg.records = {"tower": [0.0] * 300, "max_damage": [1.0] * 300, "snap-00010": [1.0] * 300}
    s = dict(lg.players())
    assert abs(sum(s.values()) - 1) < 1e-9 and abs(s[league.LEARNER] - 0.1) < 1e-9
    assert abs(s["snap-00000"] + s["snap-00010"] + s["live"] - 0.4) < 1e-9
    assert abs(s[league.EXPLOITER] - 0.2) < 1e-9 and abs(s[league.CLONE] - 0.1) < 1e-9
    assert abs(s["tower"] + s["max_damage"] - 0.2) < 1e-9
    assert abs(s["max_damage"] / s["tower"] - 0.05) < 1e-6  # by PFSP and its floor, not the builtin weights
    assert s["snap-00000"] == s["live"] > s["snap-00010"]  # not met, beaten


def test_an_empty_group_gives_its_share_to_the_others():
    lg = _league(group_focus=True, self_share=0.2, snapshot_share=0.3, exploiter="e.pt", exploiter_share=0.3)  # no clone, no builtin
    s = dict(lg.players())
    assert abs(s[league.LEARNER] - 0.2) < 1e-9 and abs(s[league.EXPLOITER] - 0.4) < 1e-9
    assert abs(s["snap-00000"] + s["snap-00010"] + s["live"] - 0.4) < 1e-9 and abs(sum(s.values()) - 1) < 1e-9
    s = dict(_league(group_focus=True, snapshot_share=0.3, builtin=(("tower", 1.0),)).players())  # no exploiter
    assert league.EXPLOITER not in s and abs(s["tower"] - 0.7) < 1e-9


def test_the_exploiter_without_groups():
    lg = _league(exploiter="e.pt", exploiter_share=0.25, snapshot_share=0.5, builtin=(("tower", 1.0),))
    s = dict(lg.players())
    assert abs(s[league.EXPLOITER] - 0.25) < 1e-9 and abs(s["tower"] - 0.25) < 1e-9
    assert league.EXPLOITER not in dict(_league(exploiter_share=0.25).players())  # no checkpoint: no exploiter


def test_the_rate_falls_by_training_time():
    cfg = league.LeagueConfig(lr=1e-4, lr_end=1e-5, lr_hours=10.0, lr_warmup_iterations=3, lr_warmup_start=0.0, lr_decay_start=1000)
    assert abs(league.rate_at(cfg, 2, 5.0) - 5e-5) < 1e-15  # warm-up as before
    assert league.rate_at(cfg, 50, 0.0) == 1e-4 and abs(league.rate_at(cfg, 50, 5.0) - 5.5e-5) < 1e-15
    assert abs(league.rate_at(cfg, 50, 20.0) - 1e-5) < 1e-15  # lr_decay_start is not read
    assert league.rate_at(league.LeagueConfig(lr=1e-4, lr_hours=10.0), 50, 5.0) == 1e-4  # no end rate: no decay


def _games(rows: list) -> dict:
    """Toy loaded games: (own team, other team, outcome, fill, actor) per sequence, two rows each."""
    n = 2 * len(rows)
    return {"kind": torch.zeros(n), "sequences": [np.arange(2 * i, 2 * i + 2) for i in range(len(rows))], "sequence_of": list(range(len(rows))),
            "seq_team": np.array([[a, b] for a, b, *_ in rows]), "seq_outcome": np.array([r[2] for r in rows], np.float32),
            "seq_fill": np.array([r[3] for r in rows]), "seq_actor": np.array([[r[4], 1 - r[4]] for r in rows]),
            "valid": torch.ones(n), "pg_weight": torch.ones(n)}  # fmt: skip


def test_team_records_over_the_whole_run_and_the_top_teams():
    lg = league.League(league.LeagueConfig(team_prior=4.0, team_min_games=2))
    idx = np.arange(5)
    # team 0 wins 3 of 3, team 1 30 of 40, team 2 one game; a heuristic sequence does not count; either seat counts
    rows = [(0, 3, 1.0, 0, 0)] * 3 + [(1, 3, 1.0, 0, 1)] * 30 + [(1, 3, -1.0, 0, 0)] * 10 + [(2, 3, 0.0, 0, 0), (4, 3, 1.0, 1, 0)]
    lg.count_teams(_games(rows), idx)
    assert lg.totals == {0: [3.0, 3], 1: [30.0, 40], 2: [0.5, 1]}
    assert abs(lg.total_rate(1) - 32 / 44) < 1e-12 and lg.total_rate(3) == 0.5
    rates, top = lg.team_tables(5, [[f"s{t}"] * 6 for t in range(5)])
    assert len(rates) == 5 and rates[0] == {"team": 0, "species": ["s0"] * 6, "wins": 3.0, "games": 3, "win_rate": 1.0}
    assert rates[3]["games"] == 0 and rates[3]["win_rate"] is None
    assert [t["team"] for t in top] == [1, 0]  # shrunk: 0.727 above 0.714; team 2 has too few games
    state = json.loads(json.dumps(lg.state()))
    again = league.League(lg.cfg)
    again.restore({**state, "snapshots": []}, "cpu")
    assert again.totals == lg.totals


def test_a_one_sided_matchup_counts_less():
    assert league.fairness(0.5, 0.5, 0.1) == 1.0 and abs(league.fairness(0.6, 0.5, 0.1) - 0.8) < 1e-12
    assert league.fairness(0.8, 0.3, 0.1) == 0.1
    lg = league.League(league.LeagueConfig(fair_floor=0.1, team_prior=0.0))
    lg.totals = {0: [3.0, 4], 1: [1.0, 2], 2: [1.0, 2]}  # 0.75, 0.5, 0.5
    d = _games([(0, 1, 1.0, 0, 0), (1, 2, 1.0, 0, 0), (0, 1, 1.0, 0, 1)])
    d["pg_weight"][1] = 0.5
    mean = lg.fair_weights(d, 0, np.arange(3))
    assert torch.allclose(d["value_weight"], torch.tensor([0.5, 0.5, 1.0, 1.0, 1.0, 1.0]))  # the other actor's rows untouched
    assert torch.allclose(d["pg_weight"], torch.tensor([0.5, 0.25, 1.0, 1.0, 1.0, 1.0])) and abs(mean - 0.75) < 1e-9


def test_species_of_the_teams_file():
    sp = league.species_of(str(league.LADDER_TEAMS))
    assert len(sp) == len(json.loads(league.LADDER_TEAMS.read_text(encoding="utf-8"))) and len(sp[0]) == 6 and all(sp[0])
    assert league.species_of(None) is None


def test_a_small_run_with_the_recipe_and_its_resume(tmp_path, net):
    torch.manual_seed(1)
    start = copy.deepcopy(net)
    for p in start.parameters():
        p.data.add_(0.01 * torch.randn_like(p))
    train.save(tmp_path / "exp.pt", start, None, {})
    cfg = league.LeagueConfig(iterations=2, games=40, envs=16, threads=2, collectors=1, snapshot_every=1, keep=2, epochs=1, minibatch=512,
                              heuristic_per_seat=0.5, branch_per_game=0.25, finishers=(("tower", 1.0),), eval_every=0, seed=3,
                              group_focus=True, snapshot_share=0.4, exploiter=str(tmp_path / "exp.pt"), exploiter_share=0.3,
                              builtin=(("tower", 1.0),), lr=1e-4, lr_end=1e-6, lr_hours=0.0005, fair_floor=0.2, team_min_games=1)  # fmt: skip
    hist = league.run(copy.deepcopy(net), cfg, tmp_path / "run", tmp_path / "data", "cpu", log=lambda *_: None)
    for h in hist:
        assert abs(h["shares"][league.EXPLOITER] - 0.3) < 1e-3 and abs(h["shares"]["tower"] - 0.3) < 1e-3
        e = h["exploiter"]
        assert e["games"] > 0 and 0 <= e["win_rate"] <= 1 and e["true_rows"] > 0 and e["optimizer_steps"] > 0 and e["skipped"] == 0
        assert 0.2 <= h["fair_weight"] <= 1 and 0.2 <= e["fair_weight"] <= 1 and h["optimizer_steps"] > 0
        assert 0 < len(h["top_teams"]) <= 10
    assert hist[0]["lr"] > hist[1]["lr"] and abs(hist[1]["lr"] - 1e-6) < 1e-12  # 1.8 s of training: the end rate
    run = tmp_path / "run"
    ck = torch.load(run / "exploiter.pt", weights_only=False)
    assert ck["optimizer"] is not None and any(not torch.equal(v, start.state_dict()[k]) for k, v in ck["model"].items())
    rates = json.loads((run / "team_rates.json").read_text())
    top = json.loads((run / "top_teams.json").read_text())["top"]
    assert len(rates) == len(json.loads(league.LADDER_TEAMS.read_text(encoding="utf-8"))) and len(rates[0]["species"]) == 6
    games = sum(r["games"] for r in rates)
    assert games > 0 and 0 < len(top) <= 10 and all({"species", "wins", "games", "win_rate", "shrunk"} <= set(t) for t in top)
    state = json.loads((run / "league.json").read_text())
    assert state["elapsed_s"] > 0 and league.EXPLOITER in state["records"]
    more = league.run(copy.deepcopy(net), league.LeagueConfig(**{**cfg.__dict__, "iterations": 3, "collectors": 2}), run, tmp_path / "data",
                      "cpu", log=lambda *_: None, resume=True)  # fmt: skip
    assert [h["iteration"] for h in more] == [3] and more[0]["hours"] >= hist[-1]["hours"] and more[0]["exploiter"]["optimizer_steps"] > 0
    assert sum(r["games"] for r in json.loads((run / "team_rates.json").read_text())) > games


def test_share_focus_starts_at_the_given_shares_and_moves_toward_trouble():
    kw = dict(share_focus=True, snapshot_share=0.35, clone="c.pt", clone_share=0.35, alpha=1.5, floor=0.05,
              builtin=(("tower", 1.0), ("max_damage", 1.0), ("best_matchup_max_damage", 1.0)))  # fmt: skip
    lg = _league(**kw)
    lg.nets = {}
    s = dict(lg.players())
    assert abs(s["live"] - 0.35) < 1e-9 and abs(s[league.CLONE] - 0.35) < 1e-9 and abs(s["tower"] - 0.1) < 1e-9
    lg.records = {"tower": [1.0] * 300, league.CLONE: [0.0] * 300}
    s = dict(lg.players())
    assert abs(sum(s.values()) - 1) < 1e-9 and s[league.CLONE] > 0.35 and s["tower"] < s["max_damage"] < 0.1

"""Training against the clone: its turns come from its network's odds in the other seat's view; the learner's own
teams and seat; the opposing teams it loses to are drawn more often."""

import copy
import json

import numpy as np
import torch

from pcsa.network.scorer import model
from pcsa.network.scorer.contract import KIND_TURN
from trainer import collect, data, league, train


class Highest(model.Net):
    """A network that is sure the opponent takes its highest-numbered possible action."""

    def forward(self, b, **kw):
        out = super().forward(b, **kw)
        prior = b["opp_prior"].float() > 0
        last = (prior * torch.arange(1, prior.shape[1] + 1, device=prior.device)).argmax(1)
        out["p_opp"] = torch.nn.functional.one_hot(last, prior.shape[1]).float()
        return out


def _highest(net) -> Highest:
    clone = Highest(net.layout, net.cfg).eval()
    clone.load_state_dict(net.state_dict())
    return clone


def test_the_clone_does_what_its_network_expects_in_the_other_seats_view(tmp_path, net):
    cfg = collect.CollectConfig(games=48, envs=16, seed=9, threads=2, players=((collect.CLONE, 1.0),), learner=collect.MODEL,
                                branch_per_game=0.0, clone=collect.CLONE, teams=league.teams_file(league.LeagueConfig()))  # fmt: skip
    info = collect.collect(cfg, tmp_path, net, "cpu", log=lambda *_: None, nets={collect.CLONE: _highest(net)})
    assert info["stats"]["clone_actions"] > 100 and info["stats"].get("clone_fallbacks", 0) <= 2
    d = data.load(sorted(tmp_path.glob("shard-*.npz")))
    learner = d["players"].index(collect.MODEL)
    rows = np.concatenate([r for r, i in zip(d["sequences"], d["sequence_of"], strict=True) if int(d["seq_actor"][i][0]) == learner])
    free = d["labelled"].numpy()[rows].astype(bool) & (d["kind"].numpy()[rows] == KIND_TURN) & (d["opp_forced"].numpy()[rows] == 0)
    free &= d["opp_action"].numpy()[rows] >= 0
    prior = d["opp_prior"].numpy()[rows][free] > 0
    expected = (prior * np.arange(1, prior.shape[1] + 1)).argmax(1)
    did = d["opp_action"].numpy()[rows][free]
    assert free.sum() > 100 and (did == expected).mean() > 0.95  # a refused action is asked again: a few differ


def test_the_learner_has_seat_0_and_its_own_teams(tmp_path, net):
    teams = league.teams_file(league.LeagueConfig())
    count = len(json.load(open(teams, encoding="utf-8")))
    cfg = collect.CollectConfig(games=40, envs=16, seed=4, threads=2, players=(("tower", 1.0),), learner=collect.MODEL, branch_per_game=0.0,
                                teams=teams, agent_weights=(0.0,) * (count - 1) + (1.0,), team_weights=(1.0,) * (count - 1) + (0.0,),
                                picker=("random", "observed:tower"))  # fmt: skip
    collect.collect(cfg, tmp_path, net, "cpu", log=lambda *_: None)
    d = data.load(sorted(tmp_path.glob("shard-*.npz")))
    learner = d["players"].index(collect.MODEL)
    mine = [i for i in d["sequence_of"] if int(d["seq_actor"][i][0]) == learner]
    assert mine and {int(d["seq_seat"][i]) for i in mine} == {0}
    assert {int(d["seq_team"][i][0]) for i in mine} == {count - 1} and all(int(d["seq_team"][i][1]) < count - 1 for i in mine)


def test_the_teams_it_loses_to_are_drawn_more_often():
    lg = league.League(league.LeagueConfig(agent_teams=1, team_focus=2.0, team_floor=0.1, team_prior=4.0))
    lg.teams = {0: [0.0] * 20, 1: [1.0] * 20}
    own, other = lg.team_weights(5)
    assert own == (0.0, 0.0, 0.0, 0.0, 1.0) and other[4] == 0.0
    assert other[0] > other[2] == other[3] > other[1] > 0  # lost to, not met (twice), beaten
    assert abs(other[1] / other[0] - 0.1) < 1e-6  # the floor
    flat = league.League(league.LeagueConfig(agent_teams=1))
    flat.teams = dict(lg.teams)
    assert flat.team_weights(5)[1] == (1.0, 1.0, 1.0, 1.0, 0.0)
    assert league.League(league.LeagueConfig()).team_weights(5) is None


def test_a_small_run_against_the_clone_and_its_resume(tmp_path, net):
    train.save(tmp_path / "clone.pt", net, None, {})
    cfg = league.LeagueConfig(iterations=2, games=60, envs=16, threads=2, collectors=1, snapshot_every=1, keep=2, epochs=1, minibatch=512,
                              heuristic_per_seat=1.0, branch_per_game=0.5, finishers=(("tower", 1.0),), eval_every=0, seed=3,
                              clone=str(tmp_path / "clone.pt"), clone_share=0.6, snapshot_share=0.4, clone_sharpen=4.0, agent_teams=1,
                              picker="random,observed:tower", team_focus=1.5, team_window=5)  # fmt: skip
    hist = league.run(copy.deepcopy(net), cfg, tmp_path / "run", tmp_path / "data", "cpu", log=lambda *_: None)
    for h in hist:
        assert league.CLONE in h["results"] and abs(h["shares"][league.CLONE] - 0.6) < 1e-6 and abs(sum(h["shares"].values()) - 1) < 0.01
        assert h["collect_stats"]["clone_actions"] > 0 and h["true_rows"] > 0 and h["optimizer_steps"] > 0
        assert h["teams"]["teams_met"] > 0
    state = json.loads((tmp_path / "run" / "league.json").read_text())
    assert state["teams"] and all(len(r) <= 5 for r in state["teams"].values())
    more = league.run(copy.deepcopy(net), league.LeagueConfig(**{**cfg.__dict__, "iterations": 3}), tmp_path / "run", tmp_path / "data", "cpu",
                      log=lambda *_: None, resume=True)  # fmt: skip
    assert [h["iteration"] for h in more] == [3] and more[0]["teams"]["teams_met"] >= hist[-1]["teams"]["teams_met"]

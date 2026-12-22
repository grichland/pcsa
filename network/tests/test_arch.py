"""Network settings for a scratch start, and matchup tokens: off, a saved network is the same; on, step-by-step play
equals the whole window, and a saved one loads the same."""

import copy
import dataclasses

import torch

import train as cli
from pcsa.network.scorer import model
from test_sliding import _games
from trainer import league, train

NEW = "d=128,heads=8,window=32,emb_move=48,matchups=1"


def test_arch_parses_into_the_networks_settings():
    assert train.arch(NEW) == {"d": 128, "heads": 8, "window": 32, "emb_move": 48, "matchups": True}
    assert train.arch("enc_hidden=128/64,tau=0.1") == {"enc_hidden": (128, 64), "tau": 0.1}


def test_a_saved_network_without_matchups_loads_strictly_as_before():
    net, ck = train.load(train.latest(cli.MODELS), "cpu")
    assert not net.cfg.matchups and net.tokens == 8 and "matchups" not in ck["config"]
    x, _ = net.embed(_games(4, 1)[1])
    assert x.shape[1] == 8


def test_matchups_step_by_step_equals_the_whole_window(tmp_path):
    like = train.latest(cli.MODELS)
    net, ck = train.fresh(like, "cpu", seed=2, changes={**train.arch(NEW), "window": 6})  # games longer than the window
    net.eval()
    assert net.tokens == 17 and train.trained(ck) == 0
    rows, b, seq = _games(12, 20)
    with torch.no_grad():
        whole = net(b, seq=seq)
        mem = model.Cache(net, len(rows[0]["mask"]))
        steps = [net(r, memory=mem, slots=torch.arange(len(r["mask"]))) for r in rows]
    for k in ("value", "matrix", "pi"):
        assert torch.allclose(whole[k], torch.cat([s[k] for s in steps]), atol=1e-5), k
    train.save(tmp_path / "m.pt", net, None, {})
    again, ck2 = train.load(tmp_path / "m.pt", "cpu")
    assert again.cfg == net.cfg and ck2["config"]["matchups"] is True
    with torch.no_grad():
        assert torch.equal(again.eval()(b, seq=seq)["matrix"], whole["matrix"])
    parts = net.describe()
    assert parts["parameters"] > train.load(like, "cpu")[0].describe()["parameters"]


def test_a_tiny_run_with_the_new_settings(tmp_path):
    net, _ = train.fresh(train.latest(cli.MODELS), "cpu", seed=1, changes=train.arch(NEW))
    small = model.Net(net.layout)
    train.save(tmp_path / "live.pt", small, None, {})
    cfg = league.LeagueConfig(iterations=1, games=24, envs=12, threads=2, collectors=1, snapshot_every=1, keep=1, epochs=1, minibatch=512,
                              heuristic_per_seat=0.0, branch_per_game=0.5, finishers=(("match", 1.0),), copy_slots=64, eval_every=0,
                              seed=3, builtin=(("tower", 1.0),), fixed=(("live", str(tmp_path / "live.pt")),), focus_all=True)  # fmt: skip
    (h,) = league.run(copy.deepcopy(net), cfg, tmp_path / "run", tmp_path / "data", "cpu", log=lambda *_: None, origin="scratch")
    assert h["optimizer_steps"] > 0 and h["skipped"] == 0 and {"tower", "live"} <= set(h["results"])
    snap, _ = train.load(tmp_path / "run" / "snapshot-snap-00001.pt", "cpu")
    assert snap.cfg.matchups and dataclasses.asdict(snap.cfg) == dataclasses.asdict(net.cfg)

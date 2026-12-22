"""Attention schemes: rolling is the earlier network (a saved one loads and answers exactly as the model at BEFORE);
sliding gives the same outputs over a whole game, step by step from a Cache, and after a replay, and trains; a run
started rolling goes on sliding."""

import json
import subprocess
import sys
import types

import numpy as np
import pytest
import torch

import champions_gym as cg
import train as cli
from pcsa.common.paths import repo_root
from pcsa.network.scorer import contract, model
from trainer import train

CLONE = repo_root() / "assets" / "models" / "clone-1218-iter-00100.pt"
BEFORE = "ac2643f"  # the last commit with the model before matchups and attention schemes
SMALL = "d=32,heads=4,window=6"
TOL = 1e-5


def _games(n, steps, seed=3):
    """n games of tower play: inputs by decision, all rows at once, and seq [n, steps]."""
    env = cg.BatchEnv(None, n, seed=seed, threads=2)
    rows = []
    for _ in range(steps):
        o = env.observe_tensors(oracle=True)
        rows.append({k: torch.from_numpy(np.asarray(getattr(o, k)).copy()) for k in contract.INPUTS})
        env.act(np.asarray(env.builtin_actions("tower")))
    b = {k: torch.cat([r[k] for r in rows]) for k in contract.INPUTS}
    return rows, b, torch.arange(n * steps).view(steps, n).T.contiguous()


def _stepped(net, rows):
    n = len(rows[0]["mask"])
    mem = model.Cache(net, n)
    with torch.no_grad():
        return [net(r, memory=mem, slots=torch.arange(n)) for r in rows], mem


def _cat(outs, k):
    return torch.cat([o[k] for o in outs])


def _model_before():
    """BEFORE's model.py, as a module of its own."""
    src = subprocess.run(["git", "show", f"{BEFORE}:src/pcsa/network/scorer/model.py"], cwd=repo_root(), capture_output=True,
                         text=True, check=True).stdout  # fmt: skip
    mod = types.ModuleType("model_before")
    sys.modules["model_before"] = mod
    exec(compile(src, "model_before.py", "exec"), mod.__dict__)
    return mod


def test_rolling_is_the_earlier_network_exactly():
    before = _model_before()
    net, ck = train.load(CLONE, "cpu")
    assert net.cfg.attention == "rolling" and "attention" not in ck["config"]
    old = before.Net(contract.layout(), before.Config(**ck["config"]))
    old.load_state_dict(ck["model"], strict=True)
    net.eval(), old.eval()
    rows, b, seq = _games(6, 24)  # longer than the window of 16
    need = torch.rand(len(b["mask"]), generator=torch.Generator().manual_seed(1)) < 0.5
    with torch.no_grad():
        for k in ("value", "matrix", "pi"):
            assert torch.equal(net(b, seq=seq, need=need)[k], old(b, seq=seq, need=need)[k]), k
        mine, theirs = model.Cache(net, 6), before.Cache(old, 6)
        for r in rows:
            a, c = net(r, memory=mine, slots=torch.arange(6)), old(r, memory=theirs, slots=torch.arange(6))
            assert torch.equal(a["matrix"], c["matrix"]) and torch.equal(a["value"], c["value"])
        hist = [{k: torch.stack([r[k][g] for r in rows[:20]]) for k in contract.INPUTS} for g in range(6)]
        mine, theirs = model.Cache(net, 6), before.Cache(old, 6)
        model.replay(net, mine, list(range(6)), hist)
        before.replay(old, theirs, list(range(6)), hist)
        for r in rows[20:]:
            a, c = net(r, memory=mine, slots=torch.arange(6)), old(r, memory=theirs, slots=torch.arange(6))
            assert torch.equal(a["matrix"], c["matrix"])
    mine, theirs = net.describe(), old.describe()
    assert mine["config"].items() >= theirs["config"].items() and mine["config"]["attention"] == "rolling"
    assert {k: v for k, v in mine.items() if k != "config"} == {k: v for k, v in theirs.items() if k != "config"}


@pytest.mark.parametrize("matchups", [False, True])
def test_sliding_whole_game_equals_step_by_step(matchups):
    net, _ = train.fresh(CLONE, "cpu", seed=2, changes=train.arch(f"{SMALL},attention=sliding,matchups={int(matchups)}"))
    net.eval()
    assert net.reach == 5 * net.cfg.layers
    rows, b, seq = _games(5, 40)  # past the window and past a band block of the training pass
    stepped, mem = _stepped(net, rows)
    assert mem.tokens.numel() == 0
    with torch.no_grad():
        whole = net(b, seq=seq)
        for k in ("value", "matrix", "pi", "opp_scores"):
            a, c = whole[k], _cat(stepped, k)
            fin = torch.isfinite(c)
            assert torch.equal(fin, torch.isfinite(a)) and torch.allclose(a[fin], c[fin], atol=TOL), k
        # games of different lengths padded at the end, only some rows needed
        short = seq.clone()
        for g, t in enumerate((40, 7, 23, 16, 1)):
            short[g, t:] = -1
        need = torch.rand(len(b["mask"]), generator=torch.Generator().manual_seed(4)) < 0.3
        part = net(b, seq=short, need=need)["value"]
        use = need & torch.isin(torch.arange(len(need)), short[short >= 0])
        assert torch.allclose(part[use], whole["value"][use], atol=TOL)


def test_sliding_saves_loads_and_replays(tmp_path):
    net, _ = train.fresh(CLONE, "cpu", seed=5, changes=train.arch(f"{SMALL},attention=sliding,matchups=1"))
    net.eval()
    train.save(tmp_path / "s.pt", net, None, {})
    again, ck = train.load(tmp_path / "s.pt", "cpu")
    assert again.cfg == net.cfg and ck["config"]["attention"] == "sliding"
    rows, b, seq = _games(4, 30, seed=9)
    with torch.no_grad():
        whole = again.eval()(b, seq=seq)
        assert torch.equal(whole["matrix"], net(b, seq=seq)["matrix"])
        for cut in (3, 21):  # inside and past the window
            mem = model.Cache(net, 8)
            hist = [{k: torch.stack([r[k][g] for r in rows[:cut]]) for k in contract.INPUTS} for g in range(4)]
            assert model.replay(net, mem, [7, 5, 3, 1], hist) == 4 * cut
            copy = model.Cache(net, 2)
            copy.grow(8)
            copy.copy_from(mem, [7, 5, 3, 1], [0, 1, 2, 3])
            for t, r in enumerate(rows[cut:], start=cut):
                out = net(r, memory=copy, slots=torch.arange(4))
                rows_t = seq[:, t]
                assert torch.allclose(out["value"], whole["value"][rows_t], atol=TOL), (cut, t)


def test_switching_keeps_the_weights():
    net, _ = train.load(CLONE, "cpu")
    slid = train.rebuilt(net, {"attention": "sliding"})
    assert slid.cfg.attention == "sliding" and all(torch.equal(a, c) for a, c in zip(net.state_dict().values(), slid.state_dict().values(), strict=True))
    rows, b, _ = _games(3, 1)
    with torch.no_grad():  # a game's first decision: the same in both schemes
        assert torch.allclose(net.eval()(b)["value"], slid.eval()(b)["value"], atol=TOL)
    with pytest.raises(ValueError, match="attention"):
        train.rebuilt(net, {"attention": "banded"})


TINY = ["--iterations", "1", "--games", "24", "--envs", "12", "--threads", "2", "--collectors", "1", "--snapshot-every", "1",
        "--keep", "3", "--epochs", "1", "--minibatch", "512", "--heuristic-per-seat", "0", "--branch-per-game", "0.5",
        "--finishers", "match=1", "--copy-slots", "64", "--eval-every", "0", "--seed", "3", "--builtin", "tower=1",
        "--teams", "pool", "--device", "cpu"]  # fmt: skip


def _main(monkeypatch, tmp_path, *argv):
    monkeypatch.setattr(cli, "HERE", tmp_path)
    monkeypatch.setattr(sys, "argv", ["train.py", *argv])
    cli.main()
    run = tmp_path / "runs" / "t"
    return json.loads((run / "config.json").read_text(encoding="utf-8")), [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines()]


def test_a_tiny_sliding_run_from_scratch(monkeypatch, tmp_path):
    config, lines = _main(monkeypatch, tmp_path, "--name", "t", "--start", "scratch", "--arch", f"{SMALL},attention=sliding", *TINY)
    assert config["model"]["config"]["attention"] == "sliding"
    assert lines[-1]["optimizer_steps"] > 0 and lines[-1]["skipped"] == 0
    assert train.load(tmp_path / "runs" / "t" / "last.pt")[0].cfg.attention == "sliding"


def test_a_rolling_run_goes_on_sliding(monkeypatch, tmp_path):
    _main(monkeypatch, tmp_path, "--name", "t", "--start", "scratch", "--arch", SMALL, *TINY)
    run = tmp_path / "runs" / "t"
    before = train.load(run / "last.pt")[0]
    assert before.cfg.attention == "rolling"
    with pytest.raises(SystemExit, match="attention"):
        _main(monkeypatch, tmp_path, "--name", "t", "--arch", "window=8", *TINY)
    config, lines = _main(monkeypatch, tmp_path, "--name", "t", "--arch", "attention=sliding", "--iterations", "2")
    assert config["changes"][-1] == {"after_iteration": 1, "settings": {"attention": ["rolling", "sliding"]}}
    assert config["model"]["config"]["attention"] == "sliding"
    assert lines[-1]["iteration"] == 2 and lines[-1]["optimizer_steps"] > 0 and lines[-1]["skipped"] == 0
    after = train.load(run / "last.pt")[0]
    snaps = {p.stem: train.load(p)[0].cfg.attention for p in run.glob("snapshot-*.pt")}
    assert after.cfg.attention == "sliding" and snaps["snapshot-snap-00001"] == "rolling" and snaps["snapshot-snap-00002"] == "sliding"

"""Shapes, masking, and one pass over a game against step-by-step play."""

import numpy as np
import torch

import champions_gym as cg
from pcsa.network.scorer import model
from pcsa.network.scorer.contract import ACTIONS, REAL_ACTIONS


def _games(net, n=12, steps=60, seed=3):
    """Tower plays; every decision goes through the network step by step. -> per (game, seat): inputs, outputs."""
    env = cg.BatchEnv(cg.TEAMS, n, seed=seed, replace_before_rows=True)
    mem = model.Cache(net, 2 * n)
    hist, outs, closed = {}, {}, set()
    for _ in range(steps):
        obs = env.observe_tensors(oracle=True)
        b = model.inputs(obs)
        seat = torch.from_numpy(np.asarray(obs.seat).astype(np.int64))
        with torch.no_grad():
            out = net(b, memory=mem, slots=torch.arange(n) * 2 + seat)
        for g in range(n):
            if g in closed:
                continue
            key = (g, int(seat[g]))
            hist.setdefault(key, []).append({k: v[g].clone() for k, v in b.items()})
            outs.setdefault(key, []).append({k: out[k][g].clone() for k in ("value", "pi", "matrix", "opp_scores", "score", "scores", "p_opp")})
        env.act(env.builtin_actions("tower"))
        closed |= set(np.flatnonzero(np.asarray(env.results().done)).tolist())  # only each slot's first game
    return hist, outs


def _whole(net, hist):
    keys = list(hist)
    rows = [r for k in keys for r in hist[k]]
    batch = {name: torch.stack([r[name] for r in rows]) for name in rows[0]}
    seq = torch.full((len(keys), max(len(hist[k]) for k in keys)), -1, dtype=torch.long)
    at = 0
    for i, k in enumerate(keys):
        seq[i, : len(hist[k])] = torch.arange(at, at + len(hist[k]))
        at += len(hist[k])
    with torch.no_grad():
        return batch, net(batch, seq=seq)


def test_shapes_and_masks(net):
    hist, _ = _games(net)
    batch, out = _whole(net, hist)
    n = len(batch["mask"])
    assert out["scores"].shape == out["opp_scores"].shape == out["pi"].shape == (n, ACTIONS)
    assert out["matrix"].shape == (n, ACTIONS, ACTIONS) and out["value"].shape == (n,)
    legal, live = batch["mask"].bool(), batch["opp_prior"] > 0
    assert not legal[:, REAL_ACTIONS:].any() and not live[:, REAL_ACTIONS:].any()  # 11-13: never legal on either side
    assert (out["pi"][~legal] == 0).all() and torch.allclose(out["pi"].sum(-1), torch.ones(n), atol=1e-5)
    assert (torch.isfinite(out["scores"]) == legal).all()
    assert (out["p_opp"][~live] == 0).all() and (torch.isfinite(out["opp_scores"]) == live).all()
    assert torch.allclose(out["opp_scores"].exp().sum(-1), torch.ones(n), atol=1e-5)
    assert (out["matrix"][:, REAL_ACTIONS:] == 0).all() and (out["matrix"][:, :, REAL_ACTIONS:] == 0).all()
    assert all(torch.isfinite(out[k]).all() for k in ("matrix", "score", "value"))
    # our scores are the matrix's rows weighted by the opponent's predicted action
    assert torch.allclose(out["score"], (out["matrix"] * out["p_opp"][:, None, :]).sum(-1), atol=1e-5)
    # no action above the cap while another is possible
    several = legal.sum(-1) > 1
    assert out["pi"][several].max() <= net.cfg.max_prob + 1e-6


def test_whole_game_equals_step_by_step(net):
    hist, outs = _games(net)
    _, whole = _whole(net, hist)
    ref = [o for k in hist for o in outs[k]]
    assert max(len(v) for v in hist.values()) >= 8
    for name in ("value", "pi", "matrix"):
        diff = max(float((whole[name][i] - ref[i][name]).abs().max()) for i in range(len(ref)))
        assert diff < 1e-4, (name, diff)


def test_short_window(lay):
    """With a short window the two ways still agree once a game is longer than it."""
    torch.manual_seed(1)
    small = model.Net(lay, model.Config(window=4)).eval()
    hist, outs = _games(small, n=8, steps=50, seed=9)
    _, whole = _whole(small, hist)
    ref = [o for k in hist for o in outs[k]]
    assert max(len(v) for v in hist.values()) > 6
    assert max(float((whole["value"][i] - ref[i]["value"]).abs()) for i in range(len(ref))) < 1e-4


def test_nothing_sees_later_decisions_or_past_the_window(lay):
    """Window 3: a decision's outputs depend on itself and the two before, and on nothing else."""
    torch.manual_seed(2)
    one = model.Net(lay, model.Config(window=3)).eval()
    hist, _ = _games(one, n=6, steps=40, seed=11)
    key = max(hist, key=lambda k: len(hist[k]))
    rows = hist[key]
    t = len(rows)
    assert t >= 7
    batch = {name: torch.stack([r[name] for r in rows]) for name in rows[0]}
    seq = torch.arange(t)[None]

    def values(changed: int) -> torch.Tensor:
        b = {k: v.clone() for k, v in batch.items()}
        b["field"][changed] += 0.5
        with torch.no_grad():
            return one(b, seq=seq)["value"]

    with torch.no_grad():
        ref = one(batch, seq=seq)["value"]
    first, last = values(0), values(t - 1)
    assert (first[:3] - ref[:3]).abs().min() > 1e-6  # decisions 0-2 see decision 0
    assert torch.allclose(first[3:], ref[3:], atol=1e-6)  # decision 3 and later do not
    assert torch.allclose(last[: t - 1], ref[: t - 1], atol=1e-6)  # nothing sees a later decision
    assert float((last[-1] - ref[-1]).abs()) > 1e-6


def test_rows_not_needed_are_left_out_and_the_others_unchanged(lay):
    torch.manual_seed(3)
    net = model.Net(lay, model.Config(window=4)).eval()
    hist, _ = _games(net, n=6, steps=50, seed=13)
    batch, whole = _whole(net, hist)
    keys = list(hist)
    seq = torch.full((len(keys), max(len(hist[k]) for k in keys)), -1, dtype=torch.long)
    at = 0
    for i, k in enumerate(keys):
        seq[i, : len(hist[k])] = torch.arange(at, at + len(hist[k]))
        at += len(hist[k])
    need = torch.zeros(at, dtype=torch.bool)
    need[seq[torch.arange(len(seq)), (seq >= 0).sum(1) - 1]] = True  # the last decision of each game
    with torch.no_grad():
        some = net(batch, seq=seq, need=need)
    assert max(len(v) for v in hist.values()) > net.cfg.window  # a game longer than the window is among them
    assert torch.allclose(some["value"][need], whole["value"][need], atol=1e-5)


def test_replay_gives_the_cache_of_stepping(lay):
    """A cache made again from a game's earlier decisions answers the next one as the stepped cache did."""
    torch.manual_seed(4)
    net = model.Net(lay, model.Config(window=4)).eval()
    hist, outs = _games(net, n=6, steps=50, seed=13)
    assert max(len(v) for v in hist.values()) > 6
    checked = 0
    for key, rows in hist.items():
        for cut in {2, len(rows) - 1}:  # a history shorter than the window, and one longer
            if not 0 < cut < len(rows):
                continue
            history = {name: torch.stack([r[name] for r in rows[:cut]]) for name in rows[0]}
            cache = model.Cache(net, 1)
            assert model.replay(net, cache, [0], [history]) == cut
            with torch.no_grad():
                out = net({name: rows[cut][name][None] for name in rows[0]}, memory=cache, slots=torch.zeros(1, dtype=torch.long))
            assert abs(float(out["value"][0] - outs[key][cut]["value"])) < 1e-4
            checked += 1
    assert checked > 6


def test_size(net):
    d = net.describe()
    assert d["parameters"] == sum(p.numel() for p in net.parameters())
    assert 0.6e6 < d["parameters"] < 0.9e6
    assert d["multiply_adds"]["first"] < d["multiply_adds"]["total"]

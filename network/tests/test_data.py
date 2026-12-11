"""The collected rows: labels against observations, the value target's sign, the cells of copied turns, the
heuristic-build sequences, and a training step on them."""

from types import SimpleNamespace

import numpy as np
import torch

import champions_gym as cg
from trainer import data, losses, train
from pcsa.network.scorer.contract import ACTIONS, INPUTS

IMITATE = SimpleNamespace(lr=1e-3, learn_tau=False, tau_lr_mult=10.0)  # the optimizer of the imitation steps


def test_labels_match_observations(collected):
    stats, d = collected["result"]["stats"], collected["data"]
    assert stats["labels_unmatched"] == 0 and stats["rows_unlabelled"] == 0
    lab = d["labelled"].numpy()
    rows = np.flatnonzero(lab)
    own, opp = d["own_action"].numpy()[rows], d["opp_action"].numpy()[rows]
    assert d["mask"].numpy()[rows, own].all()  # the action taken was legal in the observation it is stored with
    assert (opp >= 0).all() and (d["opp_prior"].numpy()[rows, opp][d["seq_fill"][_seq_of(d)[rows]] == 0] > 0).all()
    # a seat's decisions are stored in the order they were asked
    for seq in d["sequences"]:
        assert (np.diff(d["decision"].numpy()[seq]) > 0).all()
    # both seats of a turn carry each other's choice: checked in the collector against its own numbering
    assert stats["numbering_checked"] > 20 and stats["numbering_wrong"] <= 0.02 * stats["numbering_checked"]


def _seq_of(d) -> np.ndarray:
    """Row -> its sequence's place in the seq_* arrays."""
    out = np.zeros(len(d["kind"]), np.int64)
    for rows, i in zip(d["sequences"], d["sequence_of"], strict=True):
        out[rows] = i
    return out


def test_value_target_sign(collected, lay):
    d = collected["data"]
    full = [(rows, i) for rows, i in zip(d["sequences"], d["sequence_of"], strict=True) if d["seq_fill"][i] == 0]
    by_game: dict = {}
    for rows, i in full:
        by_game.setdefault(int(d["seq_game"][i]), {})[int(d["seq_seat"][i])] = (rows, float(d["seq_outcome"][i]))
    both = [g for g in by_game.values() if len(g) == 2]
    assert len(both) > 50
    assert all(g[0][1] == -g[1][1] for g in both)  # one seat's win is the other's loss
    assert all((d["target"].numpy()[rows] == out).all() for g in both for rows, out in g.values())  # gamma 1: the outcome
    # independent of the winner field: at its last decision the winner has more Pokemon standing than the loser
    own, theirs = (int(cg.FEATURES[f].columns()[0]) for f in ("G1-4.1", "G1-4.2"))
    agree = total = 0
    for g in both:
        for rows, out in g.values():
            ahead = float(d["field"][rows[-1], own] - d["field"][rows[-1], theirs])
            if out != 0 and abs(ahead) > 1e-6:
                total += 1
                agree += (ahead > 0) == (out > 0)
    assert total > 40 and agree / total > 0.8, (agree, total)


def test_copied_cells(collected):
    d, copies = collected["data"], collected["result"]["copies"]
    assert copies["roots"] > 30 and copies["played"] > 0.9 * copies["pairs"]
    rows = np.flatnonzero(d["cf_index"].numpy() >= 0)
    assert len(rows) > 60
    ok = d["cf_ok"].numpy()[d["cf_index"].numpy()[rows]]
    res = d["cf_result"].numpy()[d["cf_index"].numpy()[rows]]
    mask, prior = d["mask"].numpy()[rows].astype(bool), d["opp_prior"].numpy()[rows] > 0
    assert not (ok & ~mask[:, :, None]).any()  # a played pair's own action is legal in the row's mask
    assert not (ok & ~prior[:, None, :]).any()  # and their action is live in the row's opp_prior: the numbering holds
    assert set(np.unique(res[ok]).tolist()) <= {-1.0, 0.0, 1.0} and (res[~ok] == 0).all()
    assert 2 < ok.sum() / len(rows) < ACTIONS * ACTIONS
    assert set(d["cf_finisher"].numpy().tolist()) == {0, 1}  # both finishers were used and recorded


def test_heuristic_sequences(collected):
    d = collected["data"]
    heur = [(rows, i) for rows, i in zip(d["sequences"], d["sequence_of"], strict=True) if d["seq_fill"][i] == 1]
    assert len(heur) > 30
    truth = {}
    for rows, i in zip(d["sequences"], d["sequence_of"], strict=True):
        if d["seq_fill"][i] == 0:
            for r in rows:
                truth[(int(d["seq_game"][i]), int(d["seq_seat"][i]), int(d["decision"][r]))] = int(r)
    differ = 0
    for rows, i in heur:
        lab = d["labelled"].numpy()[rows]
        assert lab[-1] and not lab[:-1].any()  # the loss is on the last decision only
        game, seat = int(d["seq_game"][i]), int(d["seq_seat"][i])
        for r in rows:  # the same decisions as the game's own sequence, observed with a guess instead of the truth
            t = truth[(game, seat, int(d["decision"][r]))]
            assert (d["mask"][r] == d["mask"][t]).all() and (d["rows"][r, :3, :24] == d["rows"][t, :3, :24]).all()
            differ += int((d["rows"][r] != d["rows"][t]).any())
        t = truth[(game, seat, int(d["decision"][rows[-1]]))]
        assert d["own_action"][rows[-1]] == d["own_action"][t]
    assert differ > 0


def test_a_training_step(collected, lay):
    d = collected["data"]
    from pcsa.network.scorer import model

    torch.manual_seed(0)
    net = model.Net(lay)
    opt = train.optimizer_for(net, IMITATE)
    picked = data.batches(d["sequences"], 512, torch.Generator().manual_seed(0))[0]
    mb, seq = data.minibatch(d, picked, "cpu")
    assert set(INPUTS) <= set(mb) and seq.shape[0] == len(picked)
    history = [train.step(net, opt, mb, seq, losses.LossConfig()) for _ in range(80)]
    first, last = history[0], history[-1]
    assert all(np.isfinite(v) for h in history for v in h.values())
    assert last["n_opp"] > 0 and last["n_cf"] > 0 and last["n_pi"] > 0
    for k in ("pi", "opp", "value"):  # the same batch again and again: the three losses fall
        early, late = np.mean([h[k] for h in history[:5]]), np.mean([h[k] for h in history[-5:]])
        assert late < early, (k, early, late)
    # PPO reads the same batch: the model's own log-probabilities and an advantage
    mb["advantage"] = mb["target"] - mb["value_pred"]
    out = net({k: mb[k] for k in INPUTS}, seq=seq)
    loss, stats = losses.compute(out, mb, losses.LossConfig(bc=False))
    assert torch.isfinite(loss) and "approx_kl" in stats


def test_bounded_cells_and_value_train_as_win_probabilities(collected, lay):
    d = collected["data"]
    from pcsa.network.scorer import model

    torch.manual_seed(0)
    net = model.Net(lay, model.Config(bounded=True))
    opt = train.optimizer_for(net, IMITATE)
    picked = data.batches(d["sequences"], 512, torch.Generator().manual_seed(0))[0]
    mb, seq = data.minibatch(d, picked, "cpu")
    history = [train.step(net, opt, mb, seq, losses.LossConfig()) for _ in range(80)]
    assert all(np.isfinite(v) for h in history for v in h.values())
    for k in ("value", "cell", "cf", "value_mse", "cell_huber"):  # the same batch again and again: they fall
        early, late = np.mean([h[k] for h in history[:5]]), np.mean([h[k] for h in history[-5:]])
        assert late < early, (k, early, late)
    with torch.no_grad():
        out = net({k: mb[k] for k in INPUTS}, seq=seq)
    assert float(out["matrix"].abs().max()) <= 1 and float(out["value"].abs().max()) <= 1
    assert float(out["score"].abs().max()) <= 1 + 1e-5
    loss, _ = losses.compute(out, {**mb, "advantage": mb["target"] - mb["value_pred"]}, losses.LossConfig(bc=False))
    assert torch.isfinite(loss)
    raw = torch.tensor([6.0], requires_grad=True)  # sure of a win in a game that was lost
    losses._win_loss(raw, torch.tensor([-1.0])).sum().backward()
    assert float(raw.grad) > 1.5  # it still learns: tanh alone would pass almost nothing here


def test_a_build_table_from_another_pool_is_refused(tmp_path):
    import json

    import pytest

    from trainer import builds

    builds.BuildTable()  # the kept table was counted from the installed gym's pool
    raw = json.loads(builds.TABLE.read_text(encoding="utf-8"))
    raw["source"]["pool_sha256"] = "0" * 64
    (tmp_path / "table.json").write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(RuntimeError, match="make_build_table"):
        builds.BuildTable(tmp_path / "table.json")

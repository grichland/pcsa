"""The lookahead scorer with Champions Gym's SCORER.md 0.4 (0.9.0.dev5): a batch with `call` gets the dict with our own
odds (`ours`, the network's policy) and the opponent's at every root and leaf; calls 2 and up of a deeper search give
each leaf the window through its parents in the earlier calls (deeper.py), equal to a fresh pass of the network over
it. Fake batches in 0.4's shape: Champions Gym 0.9.0.dev4, installed when this was written, sends 0.3 batches.

Uses the committed checkpoint assets/models/phase-b-w16-iter-00100.pt (fixtures of test_scorer.py).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
import torch

from pcsa.network.scorer import Scorer, heads, model
from pcsa.network.scorer.contract import INPUTS, OBS
from pcsa.network.scorer.scorer import soft_clip
from tests.network.test_scorer import WORLDS, as_objects, batch, games, make_scorer, net  # noqa: F401

TOL = 1e-4


def score(s: Scorer, b: Any) -> dict[str, Any]:
    """The answer to a 0.4 batch: the dict."""
    answer = s.score(b)
    assert isinstance(answer, dict)
    return answer


def fresh(network: model.Net, seq: list[dict]) -> tuple[float, np.ndarray, np.ndarray]:
    """(value held to the scale, their odds, our policy) of the last decision after a fresh pass over `seq`."""
    with torch.no_grad():
        out = network(
            model.inputs({k: np.stack([o[k] for o in seq]) for k in INPUTS}), seq=torch.arange(len(seq))[None]
        )
    value = float(soft_clip(np.array([float(out["value"][-1])]), -1.0, 1.0)[0])
    return value, out["opp_scores"][-1].exp().numpy(), out["pi"][-1].numpy()


def first_call(roots: list[dict], history: list[list[dict]], lines: Sequence[tuple[int, dict, bool, int]]) -> dict:
    """Call 1 in 0.4's shape: per world its history and root, then `lines` (world, obs, between, prev: an index into
    `lines` or -1), as test_scorer.lines_batch, with `call`, `offset`, `level` and `parent`."""
    b = batch(5, 9, list(WORLDS[: len(roots)]), roots, [(w, obs) for w, obs, _, _ in lines], history)
    first = len(b["obs"]["mask"]) - len(lines)
    p = b["positions"]
    p["between"] = np.concatenate([np.zeros(first, bool), [between for _, _, between, _ in lines]])
    p["prev"] = np.asarray([-1] * first + [first + j if j >= 0 else -1 for _, _, _, j in lines])
    p["level"] = np.asarray([0] * first + [1] * len(lines))
    p["parent"] = np.full(first + len(lines), -1)
    b["obs"]["kind"] = np.asarray([1] * first + [2 if between else 1 for _, _, between, _ in lines], np.int32)
    return {**b, "call": 1, "offset": 0}


def later_call(call: int, offset: int, worlds: int, items: Sequence[tuple[int, dict, bool, int, int]]) -> dict:
    """Call `call`: items (world, obs, between, prev within this call or -1, parent's decision index)."""
    n = len(items)
    positions = {
        "world": np.asarray([w for w, *_ in items]), "root": np.zeros(n, bool), "root_index": np.zeros(n, np.int64),
        "history": np.zeros(n, bool), "between": np.asarray([between for _, _, between, _, _ in items], bool),
        "prev": np.asarray([prev for *_, prev, _ in items]), "after": np.zeros(n, np.int64),
        "level": np.full(n, call), "parent": np.asarray([parent for *_, parent in items]),
    }  # fmt: skip
    obs = {k: np.stack([o[k] for _, o, *_ in items]) for k in OBS}
    obs["kind"] = np.asarray([2 if between else 1 for _, _, between, _, _ in items], np.int32)
    return {"battle_key": 5, "turn": 9, "worlds": list(WORLDS[:worlds]), "call": call, "offset": offset,
            "positions": positions, "obs": obs}  # fmt: skip


def windows_of(b: dict, offset: int, known: dict[int, list[dict]]) -> dict[int, list[dict]]:
    """Each position's full window (oldest first) by decision index: a history entry's none; a root's its world's
    history and itself; any other its `prev`'s, else its parent's, else its world's root's, then itself."""
    p, n = b["positions"], len(b["obs"]["mask"])
    obs = [{k: v[i] for k, v in b["obs"].items()} for i in range(n)]
    for i in range(n):
        if p["history"][i]:
            continue
        if p["root"][i]:
            entries = [j for j in range(i) if p["history"][j] and p["world"][j] == p["world"][i]]
            known[offset + i] = [obs[j] for j in entries] + [obs[i]]
            continue
        before = offset + p["prev"][i] if p["prev"][i] >= 0 else p["parent"][i]
        before = p["root_index"][i] if before < 0 else before
        known[offset + i] = known[int(before)] + [obs[i]]
    return known


def check(network: model.Net, answer: dict, b: dict, offset: int, known: dict[int, list[dict]]) -> int:
    """Every root and leaf of `b` against a fresh pass over the last 16 of its window. -> positions checked."""
    p, checked = b["positions"], 0
    for i in range(len(b["obs"]["mask"])):
        if p["history"][i] or p["between"][i]:
            assert answer["values"][i] == 0 and not answer["odds"][i].any() and not answer["ours"][i].any()
            continue
        value, odds, pi = fresh(network, known[offset + i][-16:])
        assert abs(answer["values"][i] - value) < TOL
        assert np.abs(answer["odds"][i] - odds).max() < TOL
        assert np.abs(answer["ours"][i] - pi).max() < TOL
        checked += 1
    return checked


def test_the_heads_equal_net_forward(net, games):  # noqa: F811
    """heads.both_odds on the transformer's tokens gives Net.forward's opponent odds and policy, also where nothing is
    legal (then our odds are 0)."""
    obs = [o for g in games[:2] for o in g[:12]]
    b = model.inputs({k: np.stack([o[k] for o in obs]) for k in INPUTS})
    b["mask"][3] = 0
    with torch.no_grad():
        want = net(b)
        x, moves = net.embed(b)
        out = net._transformer(x, torch.arange(len(x))[:, None])
        theirs, ours = heads.both_odds(net, out, moves, b["rows"], b["mask"], b["opp_prior"].float())
        alone = heads.opp_odds(net, out, moves, b["opp_prior"].float())
    assert torch.allclose(theirs, want["opp_scores"].exp(), atol=1e-6) and torch.allclose(alone, theirs)
    legal = torch.ones(len(obs), dtype=torch.bool)
    legal[3] = False
    assert torch.allclose(ours[legal], want["pi"][legal], atol=1e-6) and not ours[3].any()
    assert ((ours > 0) <= b["mask"].bool()).all()


def test_a_first_call_of_0_4_gets_the_dict_with_odds_at_every_root_and_leaf(net, games):  # noqa: F811
    """Values and the roots' odds as with a 0.3 batch; their odds and ours at the leaves too, each against its own
    window; the notes name the call. As dicts and as objects."""
    g, pool = games[0], [o for game in games[3:] for o in game]
    lines = [(0, pool[0], True, -1), (0, pool[1], False, 0), (0, pool[2], False, -1), (1, pool[3], False, -1)]
    b = first_call([g[3], g[19]], [g[0:3], g[4:19]], lines)
    old = make_scorer(net).score({k: v for k, v in b.items() if k not in ("call", "offset")})
    assert isinstance(old, tuple)
    s = make_scorer(net)
    for x in (b, as_objects_later(b)):
        answer = score(s, x)
        assert set(answer) == {"values", "odds", "ours", "notes"}
        assert answer["notes"]["call"] == 1 and "call" not in old[2]
        assert np.allclose(answer["values"], old[0], atol=1e-6)
        roots = b["positions"]["root"]
        assert np.allclose(answer["odds"][roots], old[1][roots], atol=1e-6)
        assert check(net, answer, b, 0, windows_of(b, 0, {})) == 5


def test_deeper_calls_read_each_leaf_after_its_parents(net, games):  # noqa: F811
    """Calls 2 and 3 of one decision: each leaf's window is its world's history, the root, the between positions and
    leaf of each level it came through and its own between positions; with a long history the window is cut to 16."""
    g, pool = games[0], [o for game in games[3:] for o in game]
    o = lambda k: pool[k % len(pool)]  # noqa: E731
    lines = [(0, o(0), True, -1), (0, o(1), False, 0), (0, o(2), False, -1), (1, o(3), False, -1)]
    b1 = first_call([g[3], g[19]], [g[0:3], g[4:19]], lines)
    s = make_scorer(net)
    known = windows_of(b1, 0, {})
    s.score(b1)
    n1 = len(b1["obs"]["mask"])  # 3 + 1 + 15 + 1 history and roots, then the lines: leaves at n1 - 3, n1 - 2, n1 - 1
    items2 = [(0, o(10), False, -1, n1 - 3), (0, o(11), True, -1, n1 - 3), (0, o(12), False, 1, n1 - 3),
              (0, o(13), False, -1, n1 - 2), (1, o(14), True, -1, n1 - 1), (1, o(15), False, 4, n1 - 1)]  # fmt: skip
    b2 = later_call(2, n1, 2, items2)
    known = windows_of(b2, n1, known)
    answer = score(s, b2)
    assert answer["notes"]["call"] == 2 and answer["notes"]["history"] == [3, 15] and answer["notes"]["leaves"] == 4
    assert check(net, answer, b2, n1, known) == 4
    n2 = n1 + len(items2)
    b3 = later_call(
        3, n2, 2, [(0, o(20), False, -1, n1 + 2), (1, o(21), True, -1, n1 + 5), (1, o(22), False, 1, n1 + 5)]
    )
    known = windows_of(b3, n2, known)
    answer = score(s, as_objects_later(b3))
    assert check(net, answer, b3, n2, known) == 2
    assert len(known[n2 + 2]) > 16  # world 1's window was cut to its last 16


def as_objects_later(b: dict):
    """A later call as Champions Gym's ScorerBatch gives it: attributes, the positions int32 on the batch."""
    x = as_objects(b)
    x.call, x.offset = b["call"], b["offset"]
    return x


def test_a_call_that_does_not_follow_is_refused(net, games):  # noqa: F811
    g, pool = games[0], games[3]
    b1 = first_call([g[1]], [g[0:1]], [(0, pool[0], False, -1)])
    item = [(0, pool[1], False, -1, 2)]
    s = make_scorer(net)
    with pytest.raises(ValueError, match="does not follow"):
        s.score(later_call(2, 3, 1, item))  # no call 1 kept
    s.score(b1)
    with pytest.raises(ValueError, match="does not follow"):
        s.score(later_call(3, 3, 1, item))  # call 2 skipped
    with pytest.raises(ValueError, match="does not follow"):
        s.score(later_call(2, 4, 1, item))  # the offset is not the count so far
    with pytest.raises(ValueError, match="parent"):
        s.score(later_call(2, 3, 1, [(0, pool[1], False, -1, 3)]))  # a parent not among the earlier calls
    with pytest.raises(ValueError, match="root"):
        bad = later_call(2, 3, 1, item)
        bad["positions"]["root"] = np.ones(1, bool)
        s.score(bad)
    assert score(s, later_call(2, 3, 1, item))["values"].shape == (1,)
    empty = later_call(3, 4, 1, item)
    empty["positions"] = {k: v[:0] for k, v in empty["positions"].items()}
    empty["obs"] = {k: v[:0] for k, v in empty["obs"].items()}
    assert score(s, empty)["values"].shape == (0,) and s.decision.call == 3


def test_a_team_preview_batch_gets_each_positions_first_decision_value(net, games):  # noqa: F811
    """SCORER.md 0.5 (CG 0.9.0.dev7): a preview batch holds many roots per world and no history; each position is
    valued as a game's first decision, odds are zeros (pcsa's scorer refused it: "every world needs exactly one
    root", so CG fell back to the matchup preview)."""
    g = games[0]
    obs = [g[0], g[1], g[2], g[3]]
    b = batch(0, 0, list(WORLDS[:2]), [obs[0], obs[2]], [(0, obs[1]), (1, obs[3])])
    b["preview"], b["call"], b["offset"] = True, 1, 0
    b["positions"]["root"] = np.ones(len(b["obs"]["mask"]), bool)  # every position a root
    s = make_scorer(net)
    answer = score(s, b)
    n = len(b["obs"]["mask"])
    assert answer["values"].shape == (n,) and not answer["odds"].any() and answer["notes"]["preview"] == n
    for row in range(n):
        alone, _, _ = fresh(net, [{k: b["obs"][k][row] for k in INPUTS}])
        assert abs(answer["values"][row] - alone) < TOL

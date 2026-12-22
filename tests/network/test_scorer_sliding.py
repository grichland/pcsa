"""The lookahead scorer with a sliding-attention network: every root and leaf, in a first call and in deeper calls,
equals a pass of the network over its whole sequence (history, root, between positions, itself) while the history
is within the network's reach. The network is the committed checkpoint's weights with attention sliding."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from pcsa.network.scorer import model
from tests.network.test_scorer import games, make_scorer, net  # noqa: F401
from tests.network.test_scorer_depth import TOL, first_call, fresh, later_call, score, windows_of


@pytest.fixture(scope="module")
def slid(net):  # noqa: F811
    out = model.Net(net.layout, replace(net.cfg, attention="sliding"))
    out.load_state_dict(net.state_dict())
    return out.eval()


def check_whole(network: model.Net, answer: dict, b: dict, offset: int, known: dict) -> int:
    p, checked = b["positions"], 0
    for i in range(len(b["obs"]["mask"])):
        if p["history"][i] or p["between"][i]:
            assert answer["values"][i] == 0 and not answer["odds"][i].any()
            continue
        value, odds, pi = fresh(network, known[offset + i])
        assert abs(answer["values"][i] - value) < TOL
        assert np.abs(answer["odds"][i] - odds).max() < TOL
        assert np.abs(answer["ours"][i] - pi).max() < TOL
        checked += 1
    return checked


def test_sliding_scorer_reads_whole_sequences(slid, games):  # noqa: F811
    g, pool = games[0], [o for game in games[3:] for o in game]
    assert slid.reach == 60 and len(g) > 22
    o = lambda k: pool[k % len(pool)]  # noqa: E731
    lines = [(0, o(0), True, -1), (0, o(1), False, 0), (0, o(2), False, -1), (1, o(3), False, -1), (1, o(4), True, -1),
             (1, o(5), False, 4), (1, o(6), True, 4), (1, o(7), False, 6)]  # fmt: skip
    hist = [g[0:3], g[0:21]]  # the second past the window of 16
    b1 = first_call([g[3], g[21]], hist, lines)
    s = make_scorer(slid, history=40)
    assert s.history == 40
    with pytest.raises(ValueError, match="history"):
        make_scorer(slid, history=61)
    known = windows_of(b1, 0, {})
    assert check_whole(slid, score(s, b1), b1, 0, known) == 7
    n1 = len(b1["obs"]["mask"])
    first = n1 - len(lines)  # parents: world 0's leaf after a between, world 1's after two
    items2 = [(0, o(10), False, -1, first + 1), (0, o(11), True, -1, first + 1), (0, o(12), False, 1, first + 1),
              (1, o(13), False, -1, first + 7)]  # fmt: skip
    b2 = later_call(2, n1, 2, items2)
    known = windows_of(b2, n1, known)
    assert check_whole(slid, score(s, b2), b2, n1, known) == 3
    assert max(len(known[n1 + i]) for i in range(4)) > 16


def test_rolling_and_sliding_differ_past_the_window(net, slid, games):  # noqa: F811
    g = games[0][:22]
    with torch.no_grad():
        a, c = fresh(net, g)[0], fresh(slid, g)[0]
        assert abs(fresh(net, g[:1])[0] - fresh(slid, g[:1])[0]) < 1e-6  # one decision: the same
    assert abs(a - c) > 1e-6

"""The worst case over their likeliest replies (cg.read_top_p)."""

import numpy as np

from pcsa.cg.read_reply import likeliest, reread

A, B = {"kind": "move", "move": "icebeam"}, {"kind": "switch", "mon": "golisopod"}


def reply(**kw):
    world = {"weight": 1.0, "odds": [0.9, 0.1], "matrix": kw.get("matrix", [[0.5, -0.9], [0.1, 0.0]])}
    search = {"actions": [{"order": A, "score": -0.27}, {"order": B, "score": 0.05}], "worlds": [world]}
    notes = {"kind": kw.get("kind", "turn"), "player": "lookahead@depth=3,blend=0.5,rules=1", "search": search}
    return {"order": kw.get("order", B), "seq": 3, "notes": notes}


def test_likeliest_is_the_fewest_replies_holding_the_share():
    assert likeliest(np.array([0.2, 0.5, 0.3]), 0.5).tolist() == [False, True, False]
    assert likeliest(np.array([0.2, 0.5, 0.3]), 0.7).tolist() == [False, True, True]
    assert likeliest(np.array([0.2, 0.5, 0.3]), 1.0).tolist() == [True, True, True]


def test_an_unlikely_worst_case_no_longer_decides():
    got = reread(reply(), 0.5)
    assert got["order"] == A and got["notes"]["read"] == {"cg": B, "played": A} and got["seq"] == 3


def test_all_the_odds_is_cg_as_it_is():
    same = reply()
    assert reread(same, 1.0) is same and reread(same, None) is same


def test_a_choice_that_was_not_the_top_score_stays():
    for r in (reply(order=A), reply(kind="replace"), reply(matrix=[[0.5, -0.9]])):
        assert reread(r, 0.5) is r


def test_an_action_cg_cut_early_is_never_played():
    r = reply()
    r["notes"]["search"]["worlds"][0]["kept"] = [None, [0, 1]]
    assert reread(r, 0.5) is r

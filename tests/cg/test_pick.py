"""Our three chosen again from CG's preview search."""

import json

import pytest

from pcsa.cg import pick
from pcsa.common.config import CGConfig


def config(**kw):
    return CGConfig.model_construct(
        avoid_leads=kw.get("avoid", []), lead_odds=kw.get("odds"), avoid_together=kw.get("together", []),
        bring_against=kw.get("bring", {}),
    )


@pytest.fixture
def odds(tmp_path):
    path = tmp_path / "leads.json"
    path.write_text(json.dumps({"strength": {"pelipper": 3.0, "snorlax": -3.0}}), encoding="utf-8")
    return str(path)


def reply(matrix):
    names = [("ceruledge", (3, 4, 5)), ("salamence", (4, 3, 5)), ("golisopod", (5, 3, 4))]
    options = [{"mons": [lead], "picks": list(p), "score": s}
               for (lead, p), s in zip(names, (0.1, 0.9, 0.3), strict=True)]  # fmt: skip
    worlds = [{"lead": "pelipper", "weight": 0.1}, {"lead": "snorlax", "weight": 0.9}]
    return {"notes": {"search": {"options": options, "worlds": worlds, "matrix": matrix}}}


def test_the_likely_lead_decides(odds):
    r = reply([[0.8, -0.8], [0.0, 0.0], [-0.8, 0.8]])
    assert pick.repick((5, 3, 4), r, config(odds=odds)) == (3, 4, 5)


def test_an_avoided_lead_is_never_chosen(odds):
    r = reply([[0.1, 0.1], [0.9, 0.9], [0.2, 0.2]])
    assert pick.repick((4, 3, 5), r, config(odds=odds, avoid=["salamence"])) == (5, 3, 4)


def test_without_odds_only_an_avoided_lead_moves():
    r = reply([[0.1, 0.1], [0.9, 0.9], [0.2, 0.2]])
    assert pick.repick((4, 3, 5), r, config(avoid=["salamence"])) == (5, 3, 4)
    assert pick.repick((3, 4, 5), r, config(avoid=["salamence"])) == (3, 4, 5)


def test_no_search_keeps_the_pick(odds):
    assert pick.repick((0, 1, 2), {}, config(odds=odds, avoid=["salamence"])) == (0, 1, 2)
    assert pick.repick((4, 3, 5), reply([[None, 1]] * 3), config(odds=odds)) == (4, 3, 5)


def trios(matrix):
    r = reply(matrix)
    for option, back in zip(
        r["notes"]["search"]["options"], (["a", "b"], ["primarina", "b"], ["a", "b"]), strict=True
    ):
        option["mons"] += back
    return r


def test_species_not_brought_together_are_never_chosen(odds):
    r = trios([[0.1, 0.1], [0.9, 0.9], [0.2, 0.2]])
    together = [["primarina", "salamence"]]
    assert pick.repick((4, 3, 5), r, config(odds=odds, together=together)) == (5, 3, 4)
    assert pick.repick((4, 3, 5), r, config(together=together)) == (5, 3, 4)  # without odds: CG's next best score
    assert pick.repick((4, 3, 5), r, config(together=[["primarina", "golisopod"]])) == (4, 3, 5)


def test_bring_against_keeps_the_named_species_in_the_three(odds):
    names = [(["ceruledge", "primarina", "golisopod"], (3, 4, 5)), (["gholdengo", "ceruledge", "golisopod"], (1, 3, 5))]
    options = [{"mons": mons, "picks": list(p), "score": s} for (mons, p), s in zip(names, (0.9, 0.1), strict=True)]
    worlds = [{"lead": "pelipper", "weight": 0.5}, {"lead": "snorlax", "weight": 0.5}]
    r = {"notes": {"search": {"options": options, "worlds": worlds, "matrix": [[0.9, 0.9], [0.1, 0.1]]}}}
    bring = {"corviknight": ["gholdengo"]}
    theirs = ("Corviknight", "Garchomp", None)
    assert pick.repick((3, 4, 5), r, config(bring=bring), theirs) == (1, 3, 5)
    assert pick.repick((3, 4, 5), r, config(odds=odds, bring=bring), theirs) == (1, 3, 5)
    assert pick.repick((3, 4, 5), r, config(bring=bring), ("Garchomp",)) == (3, 4, 5)  # no Corviknight
    assert pick.repick((3, 4, 5), r, config(bring={"corviknight": ["dragonite"]}), theirs) == (3, 4, 5)  # not ours

"""The build catalog (pcsa.network.builds) and the evidence tracker (pcsa.network.evidence) that tools/seen_builds.py
feeds: CG's stat formula, the catalog's merge, items an event named, and turn order weighing builds."""

from __future__ import annotations

import numpy as np
import pytest

from pcsa.network import builds, evidence


@pytest.fixture(scope="module")
def dex() -> builds.Dex:
    return builds.Dex.load()


def test_speed_is_cgs_stat_formula() -> None:
    jolly, neutral = ("spe", "spa"), (None, None)
    assert evidence.stat_from_points(102, 32, "spe", jolly) == 169  # Jolly Garchomp, 32 points
    assert evidence.stat_from_points(102, 0, "spe", neutral) == 122
    assert evidence.stat_from_points(108, 2, "hp", neutral) == 185
    assert evidence.effective(169, 1, "choicescarf", par=False, tailwind=False) == 379  # 253 at +1, x1.5 floored
    assert evidence.effective(169, 0, "", par=True, tailwind=True) == 169


def test_the_catalog_merges_both_sources_and_adds_sightings() -> None:
    seen = {"species": {"garchomp": [{"count": 3, "item": "Focus Sash", "ability": "Rough Skin", "nature": "Jolly",
                                      "points": {"spe": 32}, "moves": ["Earthquake", "Outrage"]}]}}
    top = {"species": {"Garchomp": {"builds": [
        {"item": "Focus Sash", "ability": "Rough Skin", "nature": "Jolly", "points": {"spe": 32},
         "moves": ["Outrage", "Earthquake"], "score": -1.0},
        {"item": "Choice Scarf", "ability": "Rough Skin", "nature": "Jolly", "points": {"spe": 32},
         "moves": ["Outrage"], "score": -1.0}]}}}  # fmt: skip
    cat = builds.load_catalog(seen, top)["garchomp"]
    assert len(cat) == 2 and cat[0].prior == pytest.approx(3.5) and cat[1].prior == pytest.approx(0.5)
    assert cat[0].points[5] == 32 and cat[0].moves == ("earthquake", "outrage")


def test_an_item_an_event_named_counts_after_it_is_gone(dex: builds.Dex) -> None:
    tracker = evidence.Tracker(dex)
    tracker.feed([{"k": "item", "side": "opp", "mon": "garchomp", "item": "focussash", "what": "used"}])
    assert tracker.had_item["garchomp"] == "focussash"


def test_turn_order_moves_the_weight_to_faster_builds(dex: builds.Dex) -> None:
    fast = builds.Build("choicescarf", "roughskin", "jolly", (0, 0, 0, 0, 0, 32), ("outrage",), 1.0, "t")
    slow = builds.Build("leftovers", "roughskin", "brave", (0, 0, 0, 0, 0, 0), ("outrage",), 1.0, "t")
    own = [{"species": "Gholdengo", "nature": "Timid", "points": {"spe": 32}, "item": "Leftovers", "ability": ""}]
    tracker = evidence.Tracker(dex, own=own)
    tracker.feed([{"k": "turn", "n": 1}, {"k": "enter", "side": "own", "mon": "gholdengo"},
                  {"k": "enter", "side": "opp", "mon": "garchomp"}, {"k": "turn", "n": 2},
                  {"k": "move", "side": "opp", "mon": "garchomp", "move": "outrage"},
                  {"k": "move", "side": "own", "mon": "gholdengo", "move": "shadowball"}, {"k": "turn", "n": 3}])  # fmt: skip
    assert len(tracker.orders) == 1 and tracker.orders[0].first
    assert tracker.order_loglik("garchomp", fast) > tracker.order_loglik("garchomp", slow)
    assert tracker.order_loglik("garchomp", slow) == pytest.approx(np.log(evidence.ORDER_EPS))


def test_turns_that_say_nothing_about_speed_are_left_out(dex: builds.Dex) -> None:
    own = [{"species": "Gholdengo", "nature": "Timid", "points": {"spe": 32}, "item": "", "ability": ""}]
    tracker = evidence.Tracker(dex, own=own)
    tracker.feed([{"k": "turn", "n": 1}, {"k": "enter", "side": "own", "mon": "gholdengo"},
                  {"k": "move", "side": "opp", "mon": "kingambit", "move": "suckerpunch"},  # priority +1
                  {"k": "move", "side": "own", "mon": "gholdengo", "move": "shadowball"}, {"k": "turn", "n": 2},
                  {"k": "field", "effect": "trickroom", "what": "start"},
                  {"k": "move", "side": "opp", "mon": "kingambit", "move": "ironhead"},
                  {"k": "move", "side": "own", "mon": "gholdengo", "move": "shadowball"}, {"k": "turn", "n": 3}])  # fmt: skip
    assert tracker.orders == []

"""Whole-build guesses (pcsa.network.builds) and their evidence (pcsa.network.evidence): the catalog, the filters
on shown facts and legal abilities, Item Clause, and turn order moving the weights."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from pcsa.network import builds, evidence, vocab, worlds

pytest.importorskip("champions_gym")


@pytest.fixture(scope="module")
def guesser() -> builds.Guesser:
    from pcsa.network import cg_adapter

    return builds.Guesser(worlds.Tables(cg_adapter.learnset().numpy(), {}))


def mon(species: str, moves=(), item=None, ability=None, form=None) -> SimpleNamespace:
    return SimpleNamespace(species=species, form=form, moves=[(m, 8) for m in moves], item=item, ability=ability)


def flat_belief(g: builds.Guesser, species: list[str]) -> worlds.Belief:
    """A belief head that prefers nothing: every build is weighed by its prior alone."""
    n = len(species)
    return worlds.Belief(species, np.full(n, 0.5), np.full((n, len(g.tables.moves)), 1.0),
                         np.full((n, len(g.tables.items)), 1.0), np.full((n, len(g.tables.abilities)), 1.0))  # fmt: skip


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


def test_a_shown_fact_is_never_contradicted(guesser) -> None:
    p = mon("garchomp", moves=["earthquake"], item="garchompitez", form="garchompmegaz")
    belief = flat_belief(guesser, ["garchomp"])
    for seed in range(40):
        (s,), _ = guesser.guess_team([(0, p, "garchomp")], belief, None, np.random.default_rng(seed))
        assert "earthquake" in s["moves"] and s["item"] == "garchompitez"
    known = mon("garchomp", ability="roughskin")
    cands, w, n = guesser.weigh(known, "garchomp", belief, None)
    assert n > 0 and all(c is None or c.ability == "roughskin" for c in cands) and w.sum() == pytest.approx(1.0)


def test_an_item_an_event_named_counts_after_it_is_gone(guesser) -> None:
    tracker = evidence.Tracker(guesser.dex)
    tracker.feed([{"k": "item", "side": "opp", "mon": "garchomp", "item": "focussash", "what": "used"}])
    cands, _, n = guesser.weigh(mon("garchomp", item=""), "garchomp", flat_belief(guesser, ["garchomp"]), tracker)
    assert n > 0 and all(c is None or c.item == "focussash" for c in cands)


def test_item_clause_holds_and_a_teammates_shown_item_is_not_drawn(guesser) -> None:
    team = ["garchomp", "gholdengo", "rotomwash"]
    belief = flat_belief(guesser, team)
    sash = mon("gholdengo", item="focussash")
    for seed in range(60):
        sets, _ = guesser.guess_team([(0, mon("garchomp"), "garchomp"), (1, sash, "gholdengo"),
                                      (2, mon("rotomwash"), "rotomwash")], belief, None, np.random.default_rng(seed),
                                     shown_items=["focussash"])  # fmt: skip
        items = [s["item"] for s in sets if s.get("item")]
        assert len(items) == len(set(items)) and sets[1].get("item", "focussash") == "focussash"  # shown: the Game keeps it
        assert sets[0].get("item") != "focussash" and sets[2].get("item") != "focussash"


def test_only_legal_abilities_appear(guesser) -> None:
    belief = flat_belief(guesser, ["garchomp"])
    belief.ability[0][:] = 0.0
    belief.ability[0][guesser.ability_ix["levitate"]] = 1.0  # the head says an ability Garchomp cannot have
    legal = guesser.dex.abilities["garchomp"]
    for seed in range(40):
        (s,), _ = guesser.guess_team([(0, mon("garchomp"), "garchomp")], belief, None, np.random.default_rng(seed))
        assert s["ability"] in legal
    out = {"ability": "levitate"}
    guesser._legal_ability(out, mon("garchomp"), "garchomp", belief)
    assert out["ability"] in legal


def test_after_mega_evolution_the_builds_holding_its_stone_stay(guesser) -> None:
    def build(item: str, moves: list[str], count: int) -> dict:
        return {"count": count, "item": item, "ability": "Blaze", "nature": "Timid", "points": {"spe": 32},
                "moves": moves}  # fmt: skip

    seen = {"species": {"charizard": [build("Charizardite Y", ["Flamethrower", "Solar Beam"], 5),
                                      build("Charizardite Y", ["Flamethrower", "Air Slash"], 2),
                                      build("Charizardite X", ["Flare Blitz", "Dragon Dance"], 4),
                                      build("Focus Sash", ["Flamethrower", "Solar Beam"], 9)]}}  # fmt: skip
    g = builds.Guesser(guesser.tables, guesser.dex, builds.load_catalog(seen, {}))
    belief = flat_belief(g, ["charizard"])
    belief.ability[0][:] = 0.0
    belief.ability[0][g.ability_ix["drought"]] = 1.0  # the head names the Mega form's ability
    mega_y = mon("charizard", moves=["flamethrower"], ability="drought", form="charizardmegay")  # stone not named
    cands, w, n = g.weigh(mega_y, "charizard", belief, None)
    assert n == 2 and all(c is None or c.item == "charizarditey" for c in cands)
    assert w[-1] < 0.2  # the known builds keep the weight, not "other"
    shown = mon("charizard", moves=["solarbeam"], item="charizarditey", ability="drought", form="charizardmegay")
    assert g.weigh(shown, "charizard", belief, None)[2] == 1  # shown moves still narrow them
    mega_x = mon("charizard", ability="toughclaws", form="charizardmegax")
    assert [c.item for c in g.weigh(mega_x, "charizard", belief, None)[0] if c] == ["charizarditex"]
    before = mon("charizard", ability="blaze")  # not Mega Evolved: the ability is compared as before
    assert g.weigh(before, "charizard", flat_belief(g, ["charizard"]), None)[2] == 4
    assert g.weigh(mon("charizard", ability="solarpower"), "charizard", belief, None)[2] == 0


def charizard_guesser(guesser, sets: list[tuple[str, list[str], int]]) -> builds.Guesser:
    seen = {"species": {"charizard": [
        {"count": count, "item": item, "ability": "Blaze", "nature": "Timid", "points": {"spe": 32}, "moves": moves}
        for item, moves, count in sets]}}  # fmt: skip
    return builds.Guesser(guesser.tables, guesser.dex, builds.load_catalog(seen, {"species": {}}))


def leaning_belief(g: builds.Guesser, item: dict[str, float], moves: dict[str, float]) -> worlds.Belief:
    belief = flat_belief(g, ["charizard"])
    belief.item[:], belief.moves[:] = 0.01, 0.01
    for name, p in item.items():
        belief.item[0, g.item_ix[name]] = p
    for name, p in moves.items():
        belief.moves[0, g.tables.move_id[name]] = p
    return belief


def test_the_heads_moves_do_not_overturn_the_sightings_between_two_mega_stones(guesser) -> None:
    y_moves, x_moves = ["Flamethrower", "Solar Beam", "Air Slash", "Roost"], ["Flare Blitz", "Dragon Claw",
                                                                              "Dragon Dance", "Earthquake"]  # fmt: skip
    g = charizard_guesser(guesser, [("Charizardite Y", y_moves, 6), ("Charizardite X", x_moves, 4)])
    lean = {**dict.fromkeys(map(builds.to_id, x_moves), 0.7), **dict.fromkeys(map(builds.to_id, y_moves), 0.3)}
    belief = leaning_belief(g, {"charizarditex": 0.7, "charizarditey": 0.3}, lean)
    cands, w, n = g.weigh(mon("charizard"), "charizard", belief, None)
    share = {c.item: float(p) for c, p in zip(cands, w, strict=True) if c is not None}
    # multiplied out, the head's five parts made X a 98% call against 6 to 4 sightings for Y
    assert n == 2 and 0.3 < share["charizarditex"] < 0.55 and share["charizarditey"] > 0.3


def test_the_heads_moves_choose_among_the_builds_with_one_item(guesser) -> None:
    common = ["Flamethrower", "Solar Beam", "Air Slash"]
    g = charizard_guesser(guesser, [("Charizardite Y", [*common, "Roost"], 3),
                                    ("Charizardite Y", [*common, "Weather Ball"], 3)])  # fmt: skip
    belief = leaning_belief(g, {"charizarditey": 0.9}, {"flamethrower": 0.9, "solarbeam": 0.9, "airslash": 0.9,
                                                        "weatherball": 0.8, "roost": 0.05})  # fmt: skip
    cands, w, _ = g.weigh(mon("charizard"), "charizard", belief, None)
    share = {("weatherball" if "weatherball" in c.moves else "roost"): float(p)
             for c, p in zip(cands, w, strict=True) if c is not None}  # fmt: skip
    assert share["weatherball"] > share["roost"] > 0.0


def test_turn_order_moves_the_weight_to_faster_builds(guesser) -> None:
    fast = builds.Build("choicescarf", "roughskin", "jolly", (0, 0, 0, 0, 0, 32), ("outrage",), 1.0, "t")
    slow = builds.Build("leftovers", "roughskin", "brave", (0, 0, 0, 0, 0, 0), ("outrage",), 1.0, "t")
    own = [{"species": "Gholdengo", "nature": "Timid", "points": {"spe": 32}, "item": "Leftovers", "ability": ""}]
    tracker = evidence.Tracker(guesser.dex, own=own)
    tracker.feed([{"k": "turn", "n": 1}, {"k": "enter", "side": "own", "mon": "gholdengo"},
                  {"k": "enter", "side": "opp", "mon": "garchomp"}, {"k": "turn", "n": 2},
                  {"k": "move", "side": "opp", "mon": "garchomp", "move": "outrage"},
                  {"k": "move", "side": "own", "mon": "gholdengo", "move": "shadowball"}, {"k": "turn", "n": 3}])  # fmt: skip
    assert len(tracker.orders) == 1 and tracker.orders[0].first
    assert tracker.order_loglik("garchomp", fast) > tracker.order_loglik("garchomp", slow)
    assert tracker.order_loglik("garchomp", slow) == pytest.approx(np.log(evidence.ORDER_EPS))


def test_turns_that_say_nothing_about_speed_are_left_out(guesser) -> None:
    own = [{"species": "Gholdengo", "nature": "Timid", "points": {"spe": 32}, "item": "", "ability": ""}]
    tracker = evidence.Tracker(guesser.dex, own=own)
    tracker.feed([{"k": "turn", "n": 1}, {"k": "enter", "side": "own", "mon": "gholdengo"},
                  {"k": "move", "side": "opp", "mon": "kingambit", "move": "suckerpunch"},  # priority +1
                  {"k": "move", "side": "own", "mon": "gholdengo", "move": "shadowball"}, {"k": "turn", "n": 2},
                  {"k": "field", "effect": "trickroom", "what": "start"},
                  {"k": "move", "side": "opp", "mon": "kingambit", "move": "ironhead"},
                  {"k": "move", "side": "own", "mon": "gholdengo", "move": "shadowball"}, {"k": "turn", "n": 3}])  # fmt: skip
    assert tracker.orders == []


def test_mega_stones_are_in_the_vocabulary() -> None:
    assert "garchompitez" in vocab.mega_stones()


def test_serve_feeds_the_evidence_and_writes_the_battle_end_ranks(tmp_path) -> None:
    from pcsa.cg import serve

    calls: list = []
    searcher = SimpleNamespace(start_battle=lambda own: calls.append(("start", own)),
                               events=lambda ev: calls.append(("events", len(ev))),
                               end_battle=lambda: [{"species": "garchomp", "rank": 1}])  # fmt: skip
    server = SimpleNamespace(policy=SimpleNamespace(searcher=searcher), log_dir=str(tmp_path))
    serve.Server._evidence(server, '{"type": "battle_start", "own_team": [1]}')  # type: ignore[arg-type]
    serve.Server._evidence(server, {"type": "events", "events": [{"k": "turn"}]})  # type: ignore[arg-type]
    serve.Server._evidence(server, '{"type": "decision_request", "kind": "turn"}')  # type: ignore[arg-type]
    serve.Server._evidence(server, {"type": "battle_end", "battle": "b1"})  # type: ignore[arg-type]
    assert calls == [("start", [1]), ("events", 1)]
    assert '"rank": 1' in (tmp_path / "builds-b1.json").read_text(encoding="utf-8")


def test_live_bring_rates_pick_their_unseen_members(tmp_path) -> None:
    import json

    table = {"default": {"brought_rate": 0.5}, "species": {"garchomp": {"brought_rate": 0.9},
                                                         "rotom": {"brought_rate": 0.02}}}  # fmt: skip
    (tmp_path / "rates.json").write_text(json.dumps(table), encoding="utf-8")
    rates = worlds.Rates.load(str(tmp_path / "rates.json"))
    assert rates.brought("garchomp") == 0.9 and rates.brought("rotomwash") == 0.02  # the base species' rate
    assert rates.brought("snorlax") == 0.5
    preview = ["garchomp", "rotomwash", "snorlax", "gholdengo", "kingambit", "primarina"]
    team = [SimpleNamespace(species=s, form=s, revealed=s == "primarina", active=s == "primarina") for s in preview]
    battle = SimpleNamespace(opponent_preview=preview, opponent_team=team)
    belief = worlds.Belief(preview, np.array([rates.brought(s) for s in preview]), np.zeros((6, 1)),
                           np.zeros((6, 1)), np.zeros((6, 1)))  # fmt: skip
    rng, picks = np.random.default_rng(0), []
    for _ in range(400):
        three = worlds.pick_three(battle, belief, rng, "primarina")
        assert three[0] == 5 and len(set(three)) == 3  # the revealed lead is always in, first
        picks.append(three)
    share = lambda i: sum(i in t for t in picks) / len(picks)  # noqa: E731
    assert share(0) > 0.6 and share(1) < 0.05


def test_with_their_mega_out_a_second_stone_holder_is_rarely_brought() -> None:
    species = {s: {"brought_rate": 0.5, "lead_rate": 1 / 6} for s in ("charizard", "scizor", "snorlax", "rotom")}
    species["charizard"]["mega_holder"] = species["scizor"]["mega_holder"] = True
    rates = worlds.Rates(species, {"brought_rate": 0.5, "lead_rate": 1 / 6}, {}, {0: 0.7, 1: 1.3, 2: 0.1})
    preview = ["charizard", "scizor", "snorlax", "rotom", "gholdengo", "primarina"]

    def share(lead_form: str, item: str | None) -> float:
        team = [SimpleNamespace(species=s, form=lead_form if i == 0 else s, item=item if i == 0 else None,
                                revealed=i == 0, active=i == 0) for i, s in enumerate(preview)]  # fmt: skip
        battle = SimpleNamespace(opponent_preview=preview, opponent_team=team)
        belief = worlds.Belief(preview, np.full(6, 0.5), np.zeros((6, 1)), np.zeros((6, 1)), np.zeros((6, 1)), rates)
        rng = np.random.default_rng(0)
        picks = [worlds.pick_three(battle, belief, rng, "charizard") for _ in range(600)]
        assert all(t[0] == 0 and len(set(t)) == 3 for t in picks)
        return sum(1 in t for t in picks) / len(picks)

    mega, plain = share("charizardmegay", "charizarditey"), share("charizard", "lifeorb")
    assert mega < 0.1  # Charizard Mega Evolved: Scizor, the other holder, comes with it rarely
    assert plain > 0.5  # Charizard showed another item: one holder among the three is the likely case
    assert rates.pick_weights(preview, 1.0).sum() == pytest.approx(1.0)

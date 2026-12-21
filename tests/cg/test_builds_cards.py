"""The builds sweep's evidence cards (tools/builds_cards.py, builds_events.py, builds_speed.py, builds_items.py),
on small made-up event lists: a Mega the log gave no form takes its stone's form and Speed, turn orders that say
nothing of speed are kept unusable (Grassy Glide, Prankster, a missed Shell Smash boost, Illusion), a Zoroark's
turns in Illusion are its own, the items a battle rules out, the pool's sets beside the store's and the team's Mega
and items. Skipped when champions_gym (the installed wheel) is not importable."""

from __future__ import annotations

import importlib
import sys

import pytest

pytest.importorskip("champions_gym")

from pcsa.common.paths import repo_root  # noqa: E402
from pcsa.network.builds import Dex  # noqa: E402

OWN = [{"species": "garchomp", "item": "lifeorb", "ability": "roughskin", "nature": "jolly",
        "points": {"spe": 32}, "stats": {"spe": 170}}]  # fmt: skip


def _tool(name: str):
    tools = str(repo_root() / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    return importlib.import_module(name)


@pytest.fixture(scope="module")
def lex():
    return _tool("builds_common").Lex()


def _turn(n: int, opp: str, opp_move: str, *, own_move: str = "earthquake", before: tuple = ()) -> list[dict]:
    """Turn n: `before` rows, their `opp` moves first, then our Garchomp."""
    return [{"k": "turn", "n": n}, *before, {"k": "move", "side": "opp", "mon": opp, "move": opp_move},
            {"k": "move", "side": "own", "mon": "garchomp", "move": own_move}]  # fmt: skip


def _enter(opp: str) -> list[dict]:
    return [{"k": "turn", "n": 1}, {"k": "enter", "side": "own", "mon": "garchomp"},
            {"k": "enter", "side": "opp", "mon": opp}]  # fmt: skip


def _facts(events: list[dict], lex, preview: list[str]) -> list[dict]:
    events, _ = _tool("builds_events").prepare(events, preview, lex)
    tr = _tool("builds_speed").CardTracker(Dex.load(), own=OWN)
    tr.feed(events)
    tr.finish()
    return tr.facts


def test_a_formless_mega_takes_its_stones_form_and_that_forms_speed(lex) -> None:
    """An opposing Mega with no form in its mega event; Lucario's turn 5 then contradicted base Speed."""
    events = _tool("builds_events")
    stone = [{"k": "mega_stone", "side": "opp", "mon": "lucario", "stone": "lucarionitez"},
             {"k": "mega", "side": "opp", "mon": "lucario"}]  # fmt: skip
    battle = _enter("lucario") + _turn(2, "lucario", "aurasphere", before=tuple(stone))
    prepared, _ = events.prepare(battle, ["lucario"], lex)
    seen = events.Reveals(["lucario"], lex)
    seen.feed(prepared)
    got = seen.revealed("lucario")
    assert (got["mega"], got["item"], got["item_how"]) == ("Lucario-Mega-Z", "Lucarionite Z", "mega stone")
    assert seen.team()["mega_used_by"] == "Lucario"
    facts = _facts(battle, lex, ["lucario"])
    assert [(f["their_form"], f["usable"]) for f in facts] == [("lucariomegaz", True)]
    bounds = _tool("builds_speed").speed_bounds(facts, Dex.load(), "lucario", "Lucarionite Z", None)
    assert not bounds["contradiction"] and bounds["forms"] == ["lucariomegaz"]  # base Lucario cannot reach 170
    # Charizard has two Megas: the stone decides; with no stone a later row naming the form does
    x = events.fill_megas([{"k": "mega_stone", "side": "opp", "mon": "charizard", "stone": "charizarditey"},
                           {"k": "mega", "side": "opp", "mon": "charizard"}], lex)  # fmt: skip
    later = events.fill_megas([{"k": "mega", "side": "opp", "mon": "charizard"},
                               {"k": "form", "side": "opp", "mon": "charizard", "form": "charizardmegax"}], lex)  # fmt: skip
    assert (x[1]["form"], later[0]["form"]) == ("charizardmegay", "charizardmegax")


def test_the_side_moving_second_keeps_the_speed_state_the_order_was_decided_in(lex) -> None:
    """Weak Armor raised a Ceruledge's Speed after our hit; its move that turn then counted as made at +2, which
    put its Speed under half of ours (three records, 13 and 14 Dec 2026)."""
    armor = {"k": "boost", "side": "opp", "mon": "ceruledge", "stats": ["spe"], "by": 2}
    hit = [{"k": "turn", "n": 2}, {"k": "move", "side": "own", "mon": "garchomp", "move": "earthquake"}, armor,
           {"k": "move", "side": "opp", "mon": "ceruledge", "move": "bitterblade"}]  # fmt: skip
    facts = _facts(_enter("ceruledge") + hit + _turn(3, "ceruledge", "bitterblade"), lex, ["ceruledge"])
    assert [(f["they_moved_first"], f["their_stage"]) for f in facts] == [(False, 0), (True, 2)]


def test_a_baton_pass_receiver_keeps_the_speed_stage_passed_to_it(lex) -> None:
    """Scolipede passed +2 Speed to a Clefable, which then moved before our Garchomp: the card read it at +0 and gave
    Clefable a minimum Speed above ours (18 Dec 2026)."""
    boost = {"k": "boost", "side": "opp", "mon": "scolipede", "stats": ["spe"], "by": 2}
    passed = [{"k": "turn", "n": 2}, boost, {"k": "move", "side": "opp", "mon": "scolipede", "move": "batonpass"},
              {"k": "withdraw", "side": "opp", "mon": "scolipede", "pivot": True},
              {"k": "enter", "side": "opp", "mon": "clefable"},
              {"k": "move", "side": "own", "mon": "garchomp", "move": "earthquake"}]  # fmt: skip
    facts = _facts(_enter("scolipede") + passed + _turn(3, "clefable", "moonblast"), lex, ["scolipede", "clefable"])
    assert (facts[-1]["their_mon"], facts[-1]["their_stage"], facts[-1]["they_moved_first"]) == ("clefable", 2, True)
    switched = _enter("scolipede") + [{"k": "turn", "n": 2}, boost, {"k": "enter", "side": "opp", "mon": "clefable"}]
    assert (
        _facts(switched + _turn(3, "clefable", "moonblast"), lex, ["scolipede", "clefable"])[-1]["their_stage"] == 0
    )


def test_turn_orders_that_say_nothing_of_speed_are_kept_unusable(lex) -> None:
    """Grassy Glide in Grassy Terrain, Prankster on a status move (Grimmsnarl got min_speed 122 from Reflect), a
    Shell Smash whose boost row was missed, and Illusion."""
    speed = _tool("builds_speed")
    terrain = ({"k": "field", "effect": "grassyterrain", "what": "start"},)
    glide = _facts(_enter("rillaboom") + _turn(2, "rillaboom", "grassyglide", before=terrain), lex, ["rillaboom"])
    assert not glide[-1]["usable"] and "priority: theirs 1, ours 0" in glide[-1]["caveats"]
    prank = _facts(_enter("grimmsnarl") + _turn(2, "grimmsnarl", "reflect"), lex, ["grimmsnarl"])
    assert not prank[-1]["usable"] and prank[-1]["caveats"][0].startswith("possible priority: prankster")
    assert speed.speed_bounds(prank, Dex.load(), "grimmsnarl", None, None)["min_speed"] is None
    frisk = ({"k": "ability", "side": "opp", "mon": "grimmsnarl", "ability": "frisk"},)
    shown = _facts(_enter("grimmsnarl") + _turn(2, "grimmsnarl", "reflect", before=frisk), lex, ["grimmsnarl"])
    assert shown[-1]["usable"]  # it showed Frisk: no Prankster
    smash = _enter("cloyster") + _turn(2, "cloyster", "shellsmash") + _turn(3, "cloyster", "iciclespear")
    facts = _facts(smash, lex, ["cloyster"])
    assert facts[0]["usable"] and not facts[1]["usable"]
    assert facts[1]["caveats"] == ["speed boost not seen: shellsmash on turn 2"]
    seen_boost = {"k": "boost", "side": "opp", "mon": "cloyster", "stats": ["atk", "spa", "spe"], "by": 2}
    smash.insert(smash.index(next(e for e in smash if e.get("move") == "shellsmash")) + 1, seen_boost)
    assert _facts(smash, lex, ["cloyster"])[1]["caveats"] == ["their speed stage +2"]
    disguised = _facts(_illusion_battle(), lex, ["archaludon", "zoroarkhisui"])
    assert disguised[0]["their_mon"] == "zoroarkhisui" and not disguised[0]["usable"]
    assert disguised[0]["caveats"] == ["illusion: zoroarkhisui disguised as archaludon"]


def _illusion_battle() -> list[dict]:
    """A battle's first turns with Zoroark-Hisui as Archaludon."""
    return [{"k": "turn", "n": 1}, {"k": "enter", "side": "opp", "mon": "archaludon"},
            {"k": "enter", "side": "own", "mon": "garchomp"},
            {"k": "move", "side": "opp", "mon": "archaludon", "move": "bittermalice"},
            {"k": "hp", "side": "own", "mon": "garchomp", "dir": "lost", "before": 183, "after": 91},
            {"k": "move", "side": "own", "mon": "garchomp", "move": "earthquake"},
            {"k": "hp", "side": "opp", "mon": "archaludon", "dir": "lost", "before_pct": 100, "after_pct": 17},
            {"k": "volatile_end", "side": "opp", "mon": "zoroarkhisui", "effect": "illusion"},
            {"k": "turn", "n": 2}, {"k": "enter", "side": "opp", "mon": "zoroarkhisui"},
            {"k": "faint", "side": "opp", "mon": "zoroarkhisui"}]  # fmt: skip


def test_a_zoroarks_turns_in_illusion_are_its_own(lex) -> None:
    """An "Archaludon" card held Bitter Malice: it was Zoroark-Hisui, and the real Archaludon never came out."""
    events = _tool("builds_events")
    preview = ["archaludon", "zoroarkhisui", "clefable"]
    prepared, disguises = events.prepare(_illusion_battle(), preview, lex)
    seen = events.Reveals(preview, lex)
    seen.feed(prepared)
    seen.disguises = disguises
    assert seen.revealed("zoroarkhisui")["moves"] == ["Bitter Malice"] and seen.revealed("archaludon")["moves"] == []
    assert "zoroarkhisui" in seen.brought and "archaludon" not in seen.brought
    assert seen.illusion("zoroarkhisui") == {"disguised_as": ["Archaludon"], "revealed_on_turn": [1],
                                             "how": ["revealed"]}  # fmt: skip
    assert seen.illusion("archaludon") == {"was_disguise_of": ["Zoroark-Hisui"], "brought_itself": False}
    # the real Archaludon coming out later is brought
    later = [*_illusion_battle(), {"k": "turn", "n": 3}, {"k": "enter", "side": "opp", "mon": "archaludon"}]
    seen = events.Reveals(preview, lex)
    seen.feed(events.prepare(later, preview, lex)[0])
    assert "archaludon" in seen.brought


def _clues(events: list[dict], own: list[dict] = OWN) -> dict[str, dict]:
    tool, speed = _tool("builds_items"), _tool("builds_speed")
    return tool.ItemClues(speed.game_table("moves"), own, speed.legal_abilities).feed(events)


def _hp(mon: str, before: int, after: int, side: str = "opp", how: str = "lost") -> dict:
    return {"k": "hp", "side": side, "mon": mon, "dir": how, "before_pct": before, "after_pct": after}


def test_the_items_a_battle_rules_out_with_their_evidence(lex) -> None:
    out = _clues(_enter("milotic") + [
        {"k": "move", "side": "own", "mon": "garchomp", "move": "dragonclaw"}, _hp("milotic", 100, 40),
        {"k": "move", "side": "opp", "mon": "milotic", "move": "toxic"},
        {"k": "boost", "side": "opp", "mon": "milotic", "stats": ["atk", "def"], "by": -1},
        {"k": "turn", "n": 2},
        {"k": "move", "side": "opp", "mon": "milotic", "move": "scald"},
        {"k": "hp", "side": "own", "mon": "garchomp", "dir": "lost", "before": 183, "after": 120},
        {"k": "move", "side": "own", "mon": "garchomp", "move": "earthquake"}, _hp("milotic", 40, 0),
        {"k": "turn", "n": 3}])  # fmt: skip
    assert set(out["milotic"]) == {"sitrusberry", "oranberry", "assaultvest", "whiteherb", "leftovers",
                                   "choiceband", "choicespecs", "choicescarf", "lifeorb", "rockyhelmet"}  # fmt: skip
    assert out["milotic"]["sitrusberry"] == {"turn": 1, "why": "fell to 40% and no berry or heal followed"}
    sash = _clues(_enter("whimsicott") + [{"k": "move", "side": "own", "mon": "garchomp", "move": "ironhead"},
                                          _hp("whimsicott", 100, 0), {"k": "turn", "n": 2}])  # fmt: skip
    assert "focussash" in sash["whimsicott"]


def test_items_are_not_ruled_out_once_they_show_or_may_have_moved(lex) -> None:
    """Conservative: a berry that activated, a Leftovers heal, Life Orb recoil, a Knock Off and Unnerve."""
    out = _clues(_enter("milotic") + [
        {"k": "move", "side": "own", "mon": "garchomp", "move": "dragonclaw"}, _hp("milotic", 100, 40),
        {"k": "item", "side": "opp", "mon": "milotic", "item": "sitrusberry", "what": "activated"},
        _hp("milotic", 40, 65, how="restored"), {"k": "turn", "n": 2}])  # fmt: skip
    assert not out
    out = _clues(_enter("latios") + [
        {"k": "move", "side": "opp", "mon": "latios", "move": "dracometeor"},
        {"k": "hp", "side": "own", "mon": "garchomp", "dir": "lost", "before": 183, "after": 20},
        {"k": "item", "side": "opp", "mon": "latios", "item": "lifeorb", "what": "activated"},
        _hp("latios", 100, 90)])  # fmt: skip
    assert "lifeorb" not in out.get("latios", {})
    out = _clues(_enter("milotic") + [
        {"k": "move", "side": "own", "mon": "garchomp", "move": "knockoff"}, _hp("milotic", 100, 30),
        {"k": "move", "side": "opp", "mon": "milotic", "move": "recover"}, {"k": "turn", "n": 2}])  # fmt: skip
    assert not out
    unnerve = [{**OWN[0], "ability": "unnerve"}]
    out = _clues(_enter("milotic") + [
        {"k": "move", "side": "own", "mon": "garchomp", "move": "dragonclaw"}, _hp("milotic", 100, 30)], unnerve)  # fmt: skip
    assert "sitrusberry" not in out.get("milotic", {})
    # a hit at turn end from 100% (poison) leaves no Leftovers evidence: Leftovers heals before it. The log's
    # order: the cause row, then its HP row
    out = _clues(_enter("milotic") + [
        {"k": "move", "side": "opp", "mon": "milotic", "move": "recover"},
        {"k": "cause", "effect": "psn", "side": "opp", "mon": "milotic"}, _hp("milotic", 100, 88),
        {"k": "turn", "n": 2}])  # fmt: skip
    assert "leftovers" not in out.get("milotic", {})


def test_the_pool_keeps_its_own_matches_beside_the_store(lex) -> None:
    """Reviewed store builds (copied from the pool) pushed Heatran's pool sets out of pool_matches; Ditto's
    one-move pool set was dropped as not four moves."""
    cards, common = _tool("builds_cards"), _tool("builds_common")
    pool = common.pool_builds()["heatran"]
    natures = ["Hardy", "Docile", "Serious", "Bashful", "Quirky", "Lonely"]
    store = {"records": {f"b{i}/heatran": {"species": "Heatran", "reviewed_by": "test",
                                            "builds": [{**common.plain(pool[0][0]), "nature": n, "share": 50.0}]}
                         for i, n in enumerate(natures)}}  # fmt: skip
    matcher = cards.Matcher(lex, store)
    top = matcher.top("heatran", {"moves": [], "item": None, "ability": None}, "x/heatran")
    sources = [m["source"] for m in top]
    assert sources.count("store") == cards.TOP and sources.count("pool") == min(cards.TOP, len(pool))
    ditto = matcher.top("ditto", {"moves": [], "item": None, "ability": None}, "x/ditto")
    assert ditto and ditto[0]["moves"] == ["Transform"]


def test_a_card_carries_its_teams_mega_and_confirmed_items(lex) -> None:
    events = _tool("builds_events")
    preview = ["garchomp", "clefable", "rotomwash"]
    battle = [{"k": "turn", "n": 1}, {"k": "enter", "side": "opp", "mon": "garchomp"},
              {"k": "mega_stone", "side": "opp", "mon": "garchomp", "stone": "garchompitez"},
              {"k": "mega", "side": "opp", "mon": "garchomp"},
              {"k": "enter", "side": "opp", "mon": "clefable"},
              {"k": "item", "side": "opp", "mon": "clefable", "item": "leftovers", "what": "activated"}]  # fmt: skip
    seen = events.Reveals(preview, lex)
    seen.feed(events.prepare(battle, preview, lex)[0])
    assert seen.team() == {"mega_used_by": "Garchomp", "confirmed_items": {
        "Garchomp": {"item": "Garchompite Z", "how": "mega stone"},
        "Clefable": {"item": "Leftovers", "how": "shown"}}}  # fmt: skip

"""The builds sweep's evidence cards, second round (verifiers' findings of 5 Dec): White Herb keeps a Shell Smash's
Speed, a hidden Unburden voids the turn orders after the item is gone, the item rulings read the log's real row order
and windows (Disguise, Heal Block, Regenerator, Transform, Sleep Talk, the opponent's own Knock Off), and an
Illusion stint never revealed is found by a move the shown species cannot learn. Skipped when champions_gym (the
installed wheel) is not importable."""

from __future__ import annotations

import pytest

pytest.importorskip("champions_gym")

from pcsa.network.builds import Dex  # noqa: E402
from tests.cg.test_builds_cards import _clues, _enter, _facts, _hp, _tool  # noqa: E402


@pytest.fixture(scope="module")
def lex():
    return _tool("builds_common").Lex()


def _move(side: str, mon: str, move: str) -> dict:
    return {"k": "move", "side": side, "mon": mon, "move": move}


def _ours_hit(before: int, after: int) -> dict:
    return {"k": "hp", "side": "own", "mon": "garchomp", "dir": "lost", "before": before, "after": after}


def test_white_herb_keeps_a_shell_smashs_speed(lex) -> None:
    """20261205T090446: Polteageist's White Herb restored its lowered defences only; it stayed at +2 Speed."""
    battle = _enter("polteageist") + [
        _move("own", "garchomp", "earthquake"), _move("opp", "polteageist", "shellsmash"),
        {"k": "boost", "side": "opp", "mon": "polteageist", "stats": ["def", "spd"], "by": -1},
        {"k": "boost", "side": "opp", "mon": "polteageist", "stats": ["atk", "spa", "spe"], "by": 2},
        {"k": "item", "side": "opp", "mon": "polteageist", "item": "whiteherb", "what": "activated"},
        {"k": "boost_reset", "side": "opp", "mon": "polteageist", "what": "negative"},
        {"k": "turn", "n": 2}, _move("opp", "polteageist", "strengthsap"),
        _move("own", "garchomp", "earthquake")]  # fmt: skip
    facts = _facts(battle, lex, ["polteageist"])
    assert [f["their_stage"] for f in facts] == [0, 2]
    bounds = _tool("builds_speed").speed_bounds(facts, Dex.load(), "polteageist", "White Herb", None)
    assert not bounds["contradiction"] and bounds["points_by_nature"]["neutral"] is not None
    haze = [*battle[:-2], {"k": "boost_reset", "what": "all"}, *battle[-2:]]
    assert _facts(haze, lex, ["polteageist"])[-1]["their_stage"] == 0


def test_a_hidden_unburden_voids_the_orders_after_its_item_went(lex) -> None:
    """20261205T131046: Slurpuff ate its Oran Berry, then outsped our Garchomp: Unburden may have doubled it."""
    battle = _enter("slurpuff") + [
        _move("own", "garchomp", "poisonjab"), _hp("slurpuff", 100, 37),
        {"k": "item", "side": "opp", "mon": "slurpuff", "item": "oranberry", "what": "activated"},
        _hp("slurpuff", 37, 43, how="restored"), _move("opp", "slurpuff", "stickyweb"),
        {"k": "turn", "n": 2}, _move("opp", "slurpuff", "yawn"), _move("own", "garchomp", "poisonjab")]  # fmt: skip
    facts = _facts(battle, lex, ["slurpuff"])
    assert facts[0]["usable"] and not facts[1]["usable"]
    assert facts[1]["caveats"] == ["possible unburden: lost oranberry on turn 1"]
    sweet = {"k": "ability", "side": "opp", "mon": "slurpuff", "ability": "sweetveil"}
    assert _facts([*battle[:3], sweet, *battle[3:]], lex, ["slurpuff"])[1]["usable"]  # it showed Sweet Veil


def test_item_rulings_need_a_real_hit(lex) -> None:
    """A Disguise bust is no hit (20261204T202207); end-of-turn damage after a miss is none either."""
    bust = _clues(_enter("mimikyu") + [
        _move("opp", "mimikyu", "swordsdance"), _move("own", "garchomp", "dragonclaw"),
        {"k": "ability", "side": "opp", "mon": "mimikyu", "ability": "disguise"},
        {"k": "form", "side": "opp", "mon": "mimikyu", "form": "mimikyubusted"}, _hp("mimikyu", 100, 87),
        {"k": "turn", "n": 2}])  # fmt: skip
    assert "rockyhelmet" not in bust.get("mimikyu", {})
    missed = _clues(_enter("latios") + [
        _move("own", "garchomp", "protect"), _move("opp", "latios", "dracometeor"),
        {"k": "miss", "side": "own", "mon": "garchomp"}, {"k": "cause", "effect": "brn", "side": "own",
                                                          "mon": "garchomp"},
        _ours_hit(180, 169), {"k": "turn", "n": 2}])  # fmt: skip
    assert "lifeorb" not in missed.get("latios", {})
    psn = _clues(_enter("milotic") + [
        _move("opp", "milotic", "scald"), _move("own", "garchomp", "dragonclaw"),
        {"k": "miss", "side": "opp", "mon": "milotic"}, {"k": "cause", "effect": "psn", "side": "opp", "mon": "milotic"},
        _hp("milotic", 100, 88), {"k": "turn", "n": 2}])  # fmt: skip
    assert not {"rockyhelmet", "leftovers"} & set(psn.get("milotic", {}))
    hit = _clues(_enter("latios") + [_move("opp", "latios", "dracometeor"), _ours_hit(180, 60),
                                     {"k": "cause", "effect": "brn", "side": "own", "mon": "garchomp"},
                                     _ours_hit(60, 50), {"k": "turn", "n": 2}])  # fmt: skip
    assert "lifeorb" in hit["latios"]


def test_item_rulings_respect_heal_block_regenerator_and_their_own_knock_off(lex) -> None:
    blocked = _clues(_enter("milotic") + [
        _move("own", "garchomp", "psychicnoise"), _hp("milotic", 100, 70),
        {"k": "volatile", "side": "opp", "mon": "milotic", "effect": "healblock"}, {"k": "turn", "n": 2},
        _move("own", "garchomp", "earthquake"), _hp("milotic", 70, 30), {"k": "turn", "n": 3}])  # fmt: skip
    assert not {"leftovers", "sitrusberry", "oranberry"} & set(blocked.get("milotic", {}))
    regen = _clues(_enter("slowbro") + [
        _move("own", "garchomp", "earthquake"), _hp("slowbro", 100, 75), _move("opp", "slowbro", "chillyreception"),
        {"k": "withdraw", "side": "opp", "mon": "slowbro", "pivot": True},
        {"k": "enter", "side": "opp", "mon": "gholdengo"}, {"k": "turn", "n": 2},
        {"k": "withdraw", "side": "opp", "mon": "gholdengo"}, {"k": "enter", "side": "opp", "mon": "slowbro"},
        _move("own", "garchomp", "swordsdance"), {"k": "turn", "n": 3}])  # fmt: skip
    assert "leftovers" not in regen.get("slowbro", {})
    knock = _clues(_enter("tyranitar") + [  # 20261205T012154: its Knock Off moved our berry, not its item
        _move("own", "garchomp", "earthquake"), _hp("tyranitar", 100, 71), _move("opp", "tyranitar", "knockoff"),
        {"k": "item", "side": "own", "mon": "garchomp", "item": "sitrusberry", "what": "removed"},
        {"k": "turn", "n": 2}, _move("own", "garchomp", "earthquake"), _hp("tyranitar", 71, 43),
        {"k": "turn", "n": 3}])  # fmt: skip
    assert {"leftovers", "sitrusberry"} <= set(knock["tyranitar"])
    ours = _clues(_enter("tyranitar") + [
        _move("own", "garchomp", "knockoff"), _hp("tyranitar", 100, 71), {"k": "turn", "n": 2}])  # fmt: skip
    assert not ours


def test_transform_and_sleep_talk_are_not_a_second_choice(lex) -> None:
    """Transform ends a Choice lock; a move Sleep Talk called (run 20261205-014827 battle 62, Dondozo) is not
    chosen, though it is one of Dondozo's moves."""
    ditto = _clues(_enter("ditto") + [
        _move("opp", "ditto", "transform"), {"k": "transform", "side": "opp", "mon": "ditto", "into": "garchomp"},
        _move("own", "garchomp", "swordsdance"), {"k": "turn", "n": 2}, _move("opp", "ditto", "earthquake")])  # fmt: skip
    assert "choicescarf" not in ditto.get("ditto", {})
    events = _tool("builds_events")
    talk = _enter("dondozo") + [{"k": "cant", "side": "opp", "mon": "dondozo", "reason": "slp"},
                                _move("opp", "dondozo", "sleeptalk"), _move("opp", "dondozo", "wavecrash"),
                                {"k": "turn", "n": 2}, _move("opp", "dondozo", "sleeptalk")]  # fmt: skip
    prepared, _ = events.prepare(talk, ["dondozo"], lex)
    assert prepared[5]["called_by"] == "sleeptalk"
    assert "choiceband" not in _clues(prepared).get("dondozo", {})
    seen = events.Reveals(["dondozo"], lex)
    seen.feed(prepared)
    assert seen.revealed("dondozo")["moves"] == ["Sleep Talk", "Wave Crash"]


def test_an_illusion_never_revealed_shows_by_a_move_the_disguise_cannot_learn(lex) -> None:
    """Bitter Malice from an "Archaludon" that left unrevealed (or was revealed only in a later stint)."""
    events = _tool("builds_events")
    preview = ["archaludon", "zoroarkhisui", "clefable"]
    first = [{"k": "turn", "n": 1}, {"k": "enter", "side": "opp", "mon": "archaludon"},
             _move("opp", "archaludon", "bittermalice"), {"k": "turn", "n": 2},
             {"k": "withdraw", "side": "opp", "mon": "archaludon"}, {"k": "enter", "side": "opp", "mon": "clefable"}]  # fmt: skip
    later = [{"k": "turn", "n": 3}, {"k": "withdraw", "side": "opp", "mon": "clefable"},
             {"k": "enter", "side": "opp", "mon": "archaludon"}, _move("own", "garchomp", "earthquake"),
             _hp("archaludon", 100, 40), {"k": "volatile_end", "side": "opp", "mon": "zoroarkhisui",
                                          "effect": "illusion"}]  # fmt: skip
    for battle, turns in ((first, [1]), (first + later, [1, 3])):
        prepared, disguises = events.prepare(battle, preview, lex)
        seen = events.Reveals(preview, lex)
        seen.feed(prepared)
        seen.disguises = disguises
        assert seen.revealed("archaludon")["moves"] == [] and "archaludon" not in seen.brought
        assert seen.revealed("zoroarkhisui")["moves"] == ["Bitter Malice"]
        assert seen.illusion("zoroarkhisui")["revealed_on_turn"] == turns
    real = [{"k": "turn", "n": 1}, {"k": "enter", "side": "opp", "mon": "archaludon"},
            _move("opp", "archaludon", "dracometeor")]  # fmt: skip
    assert events.prepare(real, preview, lex)[1] == []

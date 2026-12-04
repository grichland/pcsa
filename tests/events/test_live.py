"""Rows -> LIVE protocol events: one event per row, nameless rows stay nameless, every event validates."""

from __future__ import annotations

import pytest

from pcsa.events.live import convert_rows
from pcsa.events.live_check import problems
from pcsa.events.live_ids import Teams

TEAMS = Teams(own=("Mamoswine", "Garchomp", "Golisopod"), opp_preview=("Glimmora", "Lucario", "Garchomp"))


def one(text: str, teams: Teams = TEAMS, side: str | None = None) -> dict:
    events, _ = convert_rows([{"turn": 1, "index": 0, "text": text, "side": side}], teams)
    assert events[0] == {"k": "turn", "n": 1}
    assert len(events) == 2
    return events[1]


@pytest.mark.parametrize(
    ("text", "event"),
    [
        ("Go! Mamoswine!", {"k": "enter", "side": "own", "mon": "mamoswine"}),
        ("U- sent out Glimmora!", {"k": "enter", "side": "opp", "mon": "glimmora"}),
        ("Mamoswine, come back!", {"k": "withdraw", "side": "own", "mon": "mamoswine"}),
        ("The opposing Lucario went back to U-!", {"k": "withdraw", "side": "opp", "mon": "lucario", "pivot": True}),
        ("Move +1 Priority: Mamoswine used Ice Shard!",
         {"k": "move", "side": "own", "mon": "mamoswine", "move": "iceshard", "priority": 1}),
        ("HP Lost: Glimmora’s HP: 100% → 1%",
         {"k": "hp", "side": "opp", "mon": "glimmora", "dir": "lost", "before_pct": 100, "after_pct": 1}),
        ("HP Lost: Mamoswine’s HP: 195 → 154",
         {"k": "hp", "side": "own", "mon": "mamoswine", "dir": "lost", "before": 195, "after": 154}),
        ("But it failed!", {"k": "fail"}),
        ("It’s extremely effective!", {"k": "result", "how": "extreme"}),
        ("The Pokémon was hit 3 times!", {"k": "hits", "n": 3}),
        ("The opposing Lucario protected itself!", {"k": "protect", "side": "opp", "mon": "lucario"}),
        ("Pointed stones float in the air on your side!", {"k": "side", "side": "own", "effect": "stealthrock",
                                                          "what": "start"}),
        ("The sandstorm subsided.", {"k": "weather", "weather": "sandstorm", "what": "end"}),
        ("The opposing Lucario had its HP restored.", {"k": "cause", "effect": "hp_restored", "side": "opp",
                                                       "mon": "lucario"}),
        ("Until Battle Ends", {"k": "unread", "text": "Until Battle Ends"}),
    ],
)
def test_rows(text: str, event: dict) -> None:
    assert one(text) == event


def test_sideless_rows_take_the_pill_side() -> None:
    for side in ("own", "opp"):  # Garchomp is on both teams: only the pill can tell
        event = one("Held Item: Garchomp’s Focus Sash", side=side)
        assert event == {"k": "item", "side": side, "mon": "garchomp", "item": "focussash", "what": "activated"}
    assert one("Ability: Glimmora’s Toxic Debris", side="opp")["side"] == "opp"


def test_unread_pill_leaves_the_side_out() -> None:
    event = one("Held Item: Glimmora’s Focus Sash")
    assert "side" not in event and event["mon"] == "glimmora"


def test_mega_form_left_out_when_the_row_fits_several() -> None:
    assert "form" not in one("Mega Evolution: Garchomp has Mega Evolved into Mega Garchomp!")
    assert one("Mega Evolution: Golisopod has Mega Evolved into Mega Golisopod!")["form"] == "golisopodmega"


def test_events_validate() -> None:
    for text in ("Go! Mamoswine!", "But it failed!", "Move: The opposing Glimmora used Stealth Rock!"):
        assert problems(one(text)) == []


def test_boost_always_sends_a_stats_list() -> None:
    assert one("Mamoswine’s Attack rose!") == {"k": "boost", "side": "own", "mon": "mamoswine", "stats": ["atk"],
                                               "by": 1}
    assert one("The opposing Lucario’s Sp. Atk and Speed rose!")["stats"] == ["spa", "spe"]


def test_name_with_no_single_legal_id_is_unread() -> None:
    assert one("Held Item: Glimmora’s Qwzxv Thing", side="opp")["k"] == "unread"
    assert one("Move: Mamoswine used Zzqqx Blast!")["k"] == "unread"


def test_pp_lost_row() -> None:
    assert one("The opposing Lucario lost 4 PP from Close Combat!") == {
        "k": "pp", "side": "opp", "mon": "lucario", "move": "closecombat", "lost": 4}
    assert problems(one("Mamoswine lost 3 PP from Earthquake!")) == []


def test_borrowed_team_wording_names_the_species() -> None:
    assert one("sent out ’s Archaludon!") == {"k": "enter", "side": "opp", "mon": "archaludon"}


def test_row_the_reader_flagged_is_unread() -> None:
    events, _ = convert_rows([{"turn": 1, "index": 0, "text": "om", "read": "unread", "reason": "no known wording"}],
                             TEAMS)
    assert events[1] == {"k": "unread", "text": "om", "category": "no known wording"}


@pytest.mark.parametrize(
    ("text", "event"),
    [
        ("Garchomp’s HP is full!", {"k": "fail", "side": "own", "mon": "garchomp", "reason": "hpfull"}),
        ("Garchomp is already drowsy.", {"k": "fail", "side": "own", "mon": "garchomp", "reason": "yawn"}),
        ("Golisopod already has a substitute!", {"k": "fail", "side": "own", "mon": "golisopod",
                                                 "reason": "substitute"}),
        ("Mamoswine is already poisoned!", {"k": "fail", "side": "own", "mon": "mamoswine", "reason": "psn"}),
        ("The opposing Lucario switched items with its target!", {"k": "once", "side": "opp", "mon": "lucario",
                                                                   "effect": "trick"}),
        ("Garchomp obtained a Choice Scarf.", {"k": "item", "side": "own", "mon": "garchomp", "item": "choicescarf",
                                               "what": "received"}),
        ("The opposing Lucario obtained a serving of Leftovers.", {"k": "item", "side": "opp", "mon": "lucario",
                                                                   "item": "leftovers", "what": "received"}),
        ("The opposing Lucario stole Garchomp’s Leftovers!", {
            "k": "item", "side": "opp", "mon": "lucario", "item": "leftovers", "what": "received",
            "of": {"side": "own", "mon": "garchomp"}}),
        ("The opposing Lucario foresaw an attack!", {"k": "once", "side": "opp", "mon": "lucario",
                                                     "effect": "futuresight_start"}),
        ("Garchomp took the Future Sight attack!", {"k": "once", "side": "own", "mon": "garchomp",
                                                    "effect": "futuresight"}),
        ("The opposing Lucario switched all changes to its Attack and Sp. Atk with its target!", {
            "k": "boost_reset", "side": "opp", "mon": "lucario", "what": "swap", "stats": ["atk", "spa"]}),
        ("Garchomp switched stat changes with its target!", {"k": "boost_reset", "side": "own", "mon": "garchomp",
                                                             "what": "swap"}),
        ("The opposing Lucario’s stat changes were all reversed!", {"k": "boost_reset", "side": "opp",
                                                                    "mon": "lucario", "what": "invert"}),
        ("The opposing Lucario switched Speed with its target!", {"k": "once", "side": "opp", "mon": "lucario",
                                                                  "effect": "speedswap"}),
        ("Grass type was added to Garchomp!", {"k": "types", "side": "own", "mon": "garchomp", "add": "grass"}),
        ("The opposing Lucario is loafing around!", {"k": "cant", "side": "opp", "mon": "lucario",
                                                     "reason": "truant"}),
        ("Garchomp became cloaked in mystical moonlight!", {"k": "cause", "effect": "healingwish", "side": "own",
                                                            "mon": "garchomp"}),
        ("The opposing Lucario is being salted!", {"k": "volatile", "side": "opp", "mon": "lucario",
                                                   "effect": "saltcure"}),
        ("Garchomp is hurt by Salt Cure!", {"k": "cause", "effect": "saltcure", "side": "own", "mon": "garchomp"}),
        ("Mamoswine must recharge!", {"k": "cant", "side": "own", "mon": "mamoswine", "reason": "recharge"}),
        ("But there was no PP left for the move!", {"k": "cant", "reason": "nopp"}),  # names no Pokemon
        ("The opposing Lucario cannot use Explosion!", {"k": "cant", "side": "opp", "mon": "lucario",
                                                        "reason": "explosion"}),
    ],
)
def test_rows_05(text: str, event: dict) -> None:
    assert one(text) == event
    assert problems(event) == []


def test_values_are_checked() -> None:
    assert problems({"k": "result", "how": "great"}) == ["value:how"]
    assert problems({"k": "boost_reset", "what": "swap", "stats": ["atk"]}) == []
    assert problems({"k": "fail", "reason": "hpfull"}) == []
    assert problems({"k": "types", "side": "own", "mon": "x", "add": "grass"}) == []
    assert problems({"k": "item", "item": "x", "what": "received", "of": "garchomp"}) == ["value:of"]


def test_a_boost_carries_exactly_one_of_by_and_to() -> None:
    boost = {"k": "boost", "side": "own", "mon": "azumarill", "stats": ["atk"]}
    assert problems({**boost, "by": 2}) == [] and problems({**boost, "to": 6}) == []
    assert problems({**boost, "to": -6}) == [] and problems({**boost, "to": 0}) == []
    assert problems(boost) == ["boost:by_or_to"]
    assert problems({**boost, "by": 6, "to": 6}) == ["boost:by_or_to"]
    assert problems({**boost, "to": 7}) == ["value:to"] and problems({**boost, "to": "6"}) == ["value:to"]


def test_a_crit_names_nothing_and_crit_is_never_a_field() -> None:
    assert problems({"k": "crit"}) == []
    assert problems({"k": "crit", "side": "own", "mon": "x"}) == ["extra:mon", "extra:side"]
    assert problems({"k": "move", "side": "own", "mon": "x", "move": "y", "crit": True}) == ["extra:crit", "never:crit"]


def test_a_screen_messages_message_is_checked() -> None:
    from pcsa.events.live_check import message_problems

    faint = {"k": "faint", "side": "own", "mon": "azumarill"}
    good = {"v": "0.10", "battle": "b", "type": "screen_messages", "turn": 1, "events": [{"k": "crit"}, faint]}
    assert message_problems(good) == []
    assert message_problems({**good, "turn": 0}) == ["screen_messages:turn"]
    assert message_problems({**good, "events": [{"k": "turn", "n": 2}]}) == ["screen_messages:kind:turn"]
    assert message_problems({**good, "events": [{"k": "faint"}]}) == ["faint:missing:side", "faint:missing:mon"]
    assert message_problems({**good, "seq": 3}) == ["screen_messages:extra:seq"]

def test_version_1_3_0_rows_meteor_beam_charge_and_a_critical_hit() -> None:
    """Seen on the moto g play, 2 Dec 2026: Meteor Beam's charge turn, and the log now writing critical hits."""
    from pcsa.battle.log_rows import RawRow
    from pcsa.events.live import Converter
    from pcsa.events.live_ids import Teams

    convert = Converter(Teams(("Steelix",), ("Aggron", "Arcanine")))
    charge = "The opposing Aggron is overflowing with space power!"
    assert convert.row(RawRow("T1#0", 1, 0, charge, "", charge)) == {"k": "prepare", "side": "opp", "mon": "aggron"}
    crit = convert.row(RawRow("T3#3", 3, 3, "A critical hit!", "", "A critical hit!"))
    assert crit == {"k": "crit"} and problems(crit) == []


def test_thunder_cage_traps_its_target() -> None:
    """Reg M-D, moto g play 2 Dec 2026: "The opposing Regieleki trapped Drampa!" (a template of 7 literal letters)."""
    from pcsa.battle.log_rows import RawRow
    from pcsa.events.live import Converter
    from pcsa.events.live_ids import Teams

    text = "The opposing Regieleki trapped Drampa!"
    event = Converter(Teams(("Drampa",), ("Regieleki",))).row(RawRow("T2#1", 2, 1, text, "", text))
    assert event == {"k": "volatile", "side": "own", "mon": "drampa", "effect": "thundercage"}


@pytest.mark.parametrize(
    ("text", "event"),
    [
        ("Charizard was subjected to torment!", {"k": "volatile", "side": "own", "mon": "charizard", "effect": "torment"}),
        (
            "Charizard’s Lum Berry snapped it out of its confusion!",
            {"k": "volatile_end", "side": "own", "mon": "charizard", "effect": "confusion"},
        ),
    ],
)
def test_torment_and_a_berry_curing_confusion(text: str, event: dict) -> None:
    """Moto g play, 2 Dec 2026 (run 20261202-202826-tower): the game's own rows, recorded as MD-005 and MD-006."""
    from pcsa.battle.log_rows import RawRow
    from pcsa.events.live import Converter
    from pcsa.events.live_ids import Teams
    from pcsa.phone.log_wording import check

    assert check("", text).valid
    assert Converter(Teams(("Charizard",), ("Kingambit",))).row(RawRow("T1#5", 1, 5, text, "", text)) == event


@pytest.mark.parametrize(
    ("text", "event"),
    [
        ("Azumarill cut its own HP and maximized its Attack!",
         {"k": "boost", "side": "own", "mon": "azumarill", "stats": ["atk"], "to": 6}),
        ("The opposing Venusaur cut its own HP and maximized its Attack!",
         {"k": "boost", "side": "opp", "mon": "venusaur", "stats": ["atk"], "to": 6}),
        ("Azumarill maxed its Attack!", {"k": "boost", "side": "own", "mon": "azumarill", "stats": ["atk"], "to": 6}),
    ],
)  # fmt: skip
def test_a_stat_set_to_its_maximum_is_a_boost_to_six(text: str, event: dict) -> None:
    """Belly Drum (moto g play, 2 Dec 2026, run 20261202-204844-tower: the row is the only record of the +6) and
    Anger Point's "maxed its Attack!" (Showdown's wording): a stage set, `to` and not `by` (LIVE 0.10)."""
    from pcsa.battle.log_rows import RawRow
    from pcsa.events.live import Converter
    from pcsa.events.live_ids import Teams
    from pcsa.phone.log_wording import check

    assert check("", text).valid
    found = Converter(Teams(("Azumarill",), ("Venusaur",))).row(RawRow("T9#6", 9, 6, text, "", text))
    assert found == event and problems(found) == []


def test_safeguard_in_the_games_own_wording() -> None:
    """Moto g play, 2 Dec 2026 (run 20261202-221946-tower): "became cloaked", where Showdown writes "cloaked itself"."""
    from pcsa.battle.log_rows import RawRow
    from pcsa.events.live import Converter
    from pcsa.events.live_ids import Teams
    from pcsa.phone.log_wording import check

    text = "The opposing side became cloaked in a mystical veil!"
    assert check("", text).valid
    event = Converter(Teams(("Charizard",), ("Kingambit",))).row(RawRow("T2#4", 2, 4, text, "", text))
    assert event == {"k": "side", "side": "opp", "effect": "safeguard", "what": "start"}


def test_magnet_rise() -> None:
    """Moto g play, 2 Dec 2026 (run 20261202-224216-tower), as Showdown writes it."""
    from pcsa.battle.log_rows import RawRow
    from pcsa.events.live import Converter
    from pcsa.events.live_ids import Teams
    from pcsa.phone.log_wording import check

    text = "The opposing Vanilluxe levitated with electromagnetism!"
    assert check("", text).valid
    event = Converter(Teams(("Azumarill",), ("Vanilluxe",))).row(RawRow("T2#2", 2, 2, text, "", text))
    assert event == {"k": "volatile", "side": "opp", "mon": "vanilluxe", "effect": "magnetrise"}


@pytest.mark.parametrize(
    ("text", "event"),
    [
        ("Go! Empoleon the Sleepy!", {"k": "enter", "side": "own", "mon": "empoleon"}),
        ("The opposing Garchomp the Peckish used Earthquake!", {"k": "move", "side": "opp", "mon": "garchomp",
                                                               "move": "earthquake"}),
    ],
)
def test_a_title_after_the_name_is_not_part_of_it(text: str, event: dict) -> None:
    """Moto g play, 3 Dec 2026 (run 20261203-020659-tower): "Go! Empoleon the Sleepy!"."""
    from pcsa.battle.log_rows import RawRow
    from pcsa.events.live import Converter
    from pcsa.events.live_ids import Teams
    from pcsa.phone.log_wording import check

    category = "Move" if " used " in text else ""
    assert check(category, text).valid
    assert Converter(Teams(("Empoleon",), ("Garchomp",))).row(RawRow("T1#0", 1, 0, text, "", text)) == event

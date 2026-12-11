"""The `screen_messages` safety nets for a send-out message the mid-turn reader lost (runs 20261204-150507-run
battle-1 turn 7, -151740-run battle-3 turn 3, -153645-run battle-3 turn 2)."""

from __future__ import annotations

from typing import cast

from pcsa.events.live_check import message_problems
from pcsa.live.battle_events import BattleEvents
from pcsa.live.screen_fill import fill
from tests.live.test_battle_events import battle, read
from tests.live.turn_rig import PREVIEW, TEAM


def turn_two(rows: list[str] | None = None) -> BattleEvents:
    b, events = battle(), BattleEvents("b-1", TEAM, PREVIEW)
    read(b, 1, ["Go! Mamoswine!", "U- sent out Glimmora!"])
    events.update(b)
    events.to_turn(2, b)
    if rows:
        read(b, 2, rows)
        events.update(b)
    return events


def test_our_lost_go_is_added_before_the_first_message_naming_the_newcomer() -> None:
    """150507 battle-1 turn 7: "Azumarill, come back!" read, "Go! Greninja!" lost, then "Greninja fainted!"."""
    events = turn_two()
    screen = events.screen_messages(2, ["Mamoswine, come back!", "The opposing Glimmora used Power Gem!",
                                        "It's super effective!", "Garchomp fainted!"])  # fmt: skip
    assert screen is not None and screen["events"] == [
        {"k": "withdraw", "side": "own", "mon": "mamoswine"},
        {"k": "enter", "side": "own", "mon": "garchomp"},
        {"k": "move", "side": "opp", "mon": "glimmora", "move": "powergem"},
        {"k": "result", "how": "super"},
        {"k": "faint", "side": "own", "mon": "garchomp"},
    ]
    assert message_problems(screen) == []


def test_our_newcomer_is_entered_even_with_its_come_back_lost_too() -> None:
    """151740 battle-3 turn 3: neither "come back" nor "Go!" read; only "Greninja fainted!" names the newcomer."""
    events = turn_two()
    screen = events.screen_messages(2, ["It's super effective!", "Garchomp fainted!"])
    assert screen is not None and screen["events"] == [
        {"k": "result", "how": "super"},
        {"k": "withdraw", "side": "own", "mon": "mamoswine"},  # our active's lost withdraw (171101 below)
        {"k": "enter", "side": "own", "mon": "garchomp"},
        {"k": "faint", "side": "own", "mon": "garchomp"},
    ]


def test_no_enter_added_for_our_active_or_one_already_given() -> None:
    events = turn_two()
    screen = events.screen_messages(2, ["Mamoswine used Earthquake!", "Mamoswine fainted!"])
    assert screen is not None and [e["k"] for e in screen["events"]] == ["move", "faint"]
    events = turn_two(["Mamoswine, come back!", "Go! Garchomp!"])  # the log's rows already hold the switch
    screen = events.screen_messages(2, ["Mamoswine, come back!", "Garchomp fainted!"])
    assert screen is not None and screen["events"] == [{"k": "faint", "side": "own", "mon": "garchomp"}]


def test_their_events_after_a_withdraw_with_no_send_out_are_dropped() -> None:
    """153645 battle-3 turn 2: "niss withdrew Whimsicott!" read, "sent out Archaludon!" lost, then "The opposing
    Archaludon's Defense rose!": CG has no opposing Pokémon in, so the boost is left out."""
    events = turn_two()
    messages = ["U- withdrew Glimmora!", "Mamoswine used Earthquake!", "The opposing Lucario's Defense rose!",
                "Mamoswine fainted!"]  # fmt: skip
    screen = events.screen_messages(2, messages)
    assert screen is not None and screen["events"] == [
        {"k": "withdraw", "side": "opp", "mon": "glimmora"},
        {"k": "move", "side": "own", "mon": "mamoswine", "move": "earthquake"},
        {"k": "faint", "side": "own", "mon": "mamoswine"},
    ]
    assert events.screen_left_out == [{"k": "boost", "side": "opp", "mon": "lucario", "stats": ["def"], "by": 1}]
    whole = events.screen_messages(2, [*messages[:1], "U- sent out Lucario!", *messages[1:]])
    assert whole is not None and len(whole["events"]) == 5 and events.screen_left_out == []


def test_fill_keeps_a_pivot_and_mega_forms() -> None:
    pivot = [{"k": "move", "side": "own", "mon": "pelipper", "move": "uturn"},
             {"k": "withdraw", "side": "own", "mon": "pelipper", "pivot": True}]  # fmt: skip
    assert fill(pivot, "pelipper") == (pivot, [])
    mega = [{"k": "mega", "side": "own", "mon": "swampert", "form": "swampertmega"},
            {"k": "faint", "side": "own", "mon": "swampertmega"}]  # fmt: skip
    assert fill(mega, "swampert") == (mega, [])


def test_our_go_after_our_pivot_answer_gets_the_lost_withdraw() -> None:
    """171101 battle-1 turn 3: U-turn and "Greninja went back to!" unread, our pivot answer sent Pelipper in, then
    only "Go! Pelipper!" read before the next replacement: CG left the lone `enter` out ("own enter without
    withdraw"). Our active's pivot withdraw goes before it."""
    events = turn_two()
    screen = events.screen_messages(2, ["Go! Garchomp!"], ("Garchomp",))
    assert screen is not None and screen["events"] == [
        {"k": "withdraw", "side": "own", "mon": "mamoswine", "pivot": True},
        {"k": "enter", "side": "own", "mon": "garchomp"},
    ]
    assert message_problems(screen) == []
    screen = events.screen_messages(
        2, ["Go! Garchomp!", "The opposing Glimmora used Power Gem!", "Garchomp fainted!"]
    )
    assert screen is not None and screen["events"][0] == {"k": "withdraw", "side": "own", "mon": "mamoswine"}
    assert len(screen["events"]) == 4  # not an answer of ours: our switch's "come back!" was lost


def test_no_withdraw_added_when_read_after_a_faint_or_already_in_the_log() -> None:
    events = turn_two()
    read_withdraw = events.screen_messages(2, ["Mamoswine went back to!", "Go! Garchomp!"], ("Garchomp",))
    assert read_withdraw is not None and read_withdraw["events"] == [
        {"k": "withdraw", "side": "own", "mon": "mamoswine", "pivot": True},
        {"k": "enter", "side": "own", "mon": "garchomp"},
    ]
    fainted = events.screen_messages(2, ["Mamoswine fainted!", "Go! Garchomp!"], ("Garchomp",))
    assert fainted is not None and [e["k"] for e in fainted["events"]] == ["faint", "enter"]
    dragged = events.screen_messages(2, ["Garchomp was dragged out!"])
    assert dragged is not None and [e["k"] for e in dragged["events"]] == ["enter"]
    events = turn_two(["Mamoswine went back to!", "Go! Garchomp!"])  # the log's rows hold the switch
    assert events.screen_messages(2, ["Go! Garchomp!"], ("Garchomp",)) is None


def test_no_withdraw_added_when_the_action_screen_gave_the_enter() -> None:
    """The action screen gave our enter this turn (screen_shows, run 20261203-031741-tower) and CG has Garchomp in:
    a withdraw of Mamoswine would be CG's anomaly "own mamoswine is not active"."""
    events = turn_two()
    events.screen_shows("garchomp")
    named = events.screen_messages(2, ["Garchomp used Earthquake!", "Garchomp fainted!"])
    assert named is not None and [(e["k"], e["mon"]) for e in named["events"]] == [
        ("move", "garchomp"),
        ("faint", "garchomp"),
    ]
    go = events.screen_messages(2, ["Go! Garchomp!", "Garchomp fainted!"], ("Garchomp",))
    assert go is not None and go["events"] == [{"k": "faint", "side": "own", "mon": "garchomp"}]


def test_the_turn_pipeline_gives_our_replacement_answers_of_the_turn() -> None:
    """The answers come from what forced() recorded for the turn (171101: "forced replacement: sent in Pelipper")."""
    from pcsa.live.turn import TurnPipeline

    b, events = battle(), BattleEvents("b-1", TEAM, PREVIEW)
    read(b, 1, ["Go! Mamoswine!", "U- sent out Glimmora!"])
    events.update(b)
    events.to_turn(2, b)
    b.last_turn = 1  # turn 1 read: turn 2 is being played
    b.actions[2] = ["Mamoswine: Earthquake", "forced replacement: sent in Garchomp"]
    screen = TurnPipeline._screen_messages(cast(TurnPipeline, None), b, events, ["Go! Garchomp!"])
    assert screen is not None and screen["events"][0] == {"k": "withdraw", "side": "own", "mon": "mamoswine",
                                                          "pivot": True}  # fmt: skip

"""The `screen_messages` safety nets for a send-out message the mid-turn reader lost (runs 20261204-150507-run
battle-1 turn 7, -151740-run battle-3 turn 3, -153645-run battle-3 turn 2)."""

from __future__ import annotations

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

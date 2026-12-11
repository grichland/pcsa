"""The outcome from the battle's last messages when no result screen showed (run 20261203-093959-tower: the
opponent forfeited while our last taps went in; "You defeated Y!" was read mid-turn, then came the rewards)."""

from __future__ import annotations

from types import SimpleNamespace

from pcsa.live.midturn import outcome_since
from pcsa.phone.fields import battle_message_outcome


def session(messages: list[tuple[float, str]]):
    reader = SimpleNamespace(since=lambda at: [SimpleNamespace(text=t) for when, t in messages if when > at])
    return reader


def test_the_last_outcome_message_of_this_battle_decides() -> None:
    s = session([(5.0, "You lost to Z!"), (11.0, "Gliscor used Toxic!"),
                 (12.0, "The battle has ended due to a forfeit."), (13.0, "You defeated Y!")])  # fmt: skip
    assert outcome_since(s, 10.0) == "win"
    assert outcome_since(session([(5.0, "You lost to Z!"), (11.0, "Gliscor used Toxic!")]), 10.0) is None


def test_only_the_game_s_own_outcome_lines_count() -> None:
    assert battle_message_outcome("You defeated Y!") == "win"
    assert battle_message_outcome("You lost to Pokemon Trainer Y!") == "loss"
    assert battle_message_outcome("The battle has ended due to a forfeit.") is None
    assert outcome_since(None, 0.0) is None

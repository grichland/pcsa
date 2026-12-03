"""Moves read off the team card become the game's move names, or unknown (run 20261203-120526-tower: the big slot
number "2" on Corviknight's card read as a "Z" after U-turn, and CG was sent the move "uturnz")."""

from __future__ import annotations

from pcsa.battle import game
from pcsa.phone.team_sheet import ReadField, move_field


def read(value: str) -> ReadField:
    return ReadField(value, "known", 0.95, (0, 0, 1, 1), value)


def test_a_stray_character_after_the_move_is_dropped() -> None:
    assert game.canonical_move("U-turnZ") == "U-turn"
    assert game.canonical_move("Double-Edge") == "Double-Edge"
    assert move_field(read("U-turnZ")).value == "U-turn"


def test_a_reading_that_names_no_move_is_unknown() -> None:
    got = move_field(read("Flarnethrower"))
    assert (got.value, got.status, got.raw) == (None, "unknown", "Flarnethrower")
    empty = ReadField(None, "none", 0.9, (0, 0, 1, 1))
    assert move_field(empty) is empty

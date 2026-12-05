"""Cycle-5 live reads (run 20261204-191607-run): one message read with its trainer's name differently is one
message; our pivot out (U-turn) means a replacement is due; a move list caught with fewer than four rows is read
again once it settles."""

from __future__ import annotations

from types import SimpleNamespace

from pcsa.common.types import Observation, Screen
from pcsa.live.midturn import Message, message_key, own_faint_since
from pcsa.live.move_peek import settled_moves
from pcsa.phone.ocr import REFERENCE


def test_a_trainer_name_read_differently_is_the_same_message() -> None:
    sableye = ["Lwithdrew Sableye!", "withdrew Sableye!", "C withdrew Sableye!", "U withdrew Sableye!"]
    assert len({message_key(t) for t in sableye}) == 1
    rotom = [
        "The opposing Rotom went back to ZL)!",
        "The opposing Rotom went back to L)!",
        "The opposing Rotom went back to ZL!",
    ]
    assert len({message_key(t) for t in rotom}) == 1
    assert message_key("Pelipper went back to pca!") == message_key("Pelipper went back to pcsa!")
    assert message_key("CLI sent out Rotom!") != message_key("CLI sent out Sableye!")
    assert message_key("Go! Swampert!") != message_key("Go! Greninja!")


class Reader:
    def __init__(self, *texts: str) -> None:
        self.messages = [Message(1.0 + k, t, 0.97) for k, t in enumerate(texts)]

    def since(self, at: float) -> list[Message]:
        return [m for m in self.messages if m.at > at]


def test_our_pivot_out_means_a_replacement_is_due() -> None:
    assert own_faint_since(Reader("Pelipper used U-turn!", "Pelipper went back to pcsa!"), 0.0)
    assert not own_faint_since(
        Reader("The opposing Rotom used Volt Switch!", "The opposing Rotom went back to ZL!"), 0.0
    )


def moves(n: int) -> Observation:
    rows = tuple(SimpleNamespace(slot=k, name=f"move{k}") for k in range(n))
    return Observation(Screen.MOVES, REFERENCE, frozenset(), {"moves": rows}, "move rows with PP", ())


class Phone:
    def __init__(self, *frames: Observation) -> None:
        self.frames, self.reads = list(frames), 0

    def observe(self, _why: str) -> tuple[Observation, None]:
        self.reads += 1
        return self.frames.pop(0), None


class Clock:
    def __init__(self) -> None:
        self.slept = 0.0

    def sleep(self, s: float) -> None:
        self.slept += s


def test_a_move_list_caught_sliding_in_is_read_again() -> None:
    phone, clock = Phone(moves(4)), Clock()
    assert len(settled_moves(phone, clock, moves(2)).fields["moves"]) == 4 and phone.reads == 1
    phone = Phone()
    full = moves(4)
    assert settled_moves(phone, clock, full) is full and phone.reads == 0  # a full list: no extra read
    phone = Phone(moves(3), moves(3))
    assert len(settled_moves(phone, clock, moves(2)).fields["moves"]) == 3 and phone.reads == 2  # bounded


def test_a_message_read_without_a_space_is_the_same_message() -> None:
    """Run 20261204-223310-run battle 4 turn 8: "Dragonite fainted!" three times, once as "Dragonitefainted!"."""
    assert message_key("Dragonitefainted!") == message_key("Dragonite fainted!")


def test_a_clipped_type_name_is_its_one_type() -> None:
    from pcsa.battle.type_names import type_name

    assert type_name("ce") == "ice" and type_name("Ice") == "ice" and type_name("ire") == "fire"
    assert type_name("r") is None and type_name("zz") is None and type_name("") is None

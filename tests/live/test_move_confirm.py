"""The move list back over our move: a confirming tap that did not register is tapped again; a refusal is not."""

from __future__ import annotations

from types import SimpleNamespace

from pcsa.common.types import Observation, Screen
from pcsa.live.move_confirm import finish_move


def session(label: str, messages: list[str], **last):
    taps: list = []
    now = [100.0]
    reader = SimpleNamespace(since=lambda at: [SimpleNamespace(text=t) for t in messages])
    executor = SimpleNamespace(point=lambda name, row, label: (name, row, label))
    return SimpleNamespace(
        battle=SimpleNamespace(finished=False, index=1, last_action={"label": label, **last}),
        turns=SimpleNamespace(midturn=reader, submitted_at=0.0),
        phone=SimpleNamespace(executor=executor),
        clock=SimpleNamespace(now=lambda: now[0]),
        execute=lambda plan, screen, obs: taps.extend(plan),
    ), taps


def moves(focused: int | None) -> Observation:
    return Observation(Screen.MOVES, (2340, 1080), fields={"focused_row": focused})


def test_our_focused_row_with_no_message_is_tapped_again() -> None:
    """Run 20261203-033051-tower: Ice Beam (row 2) focused, the game silent; it was taken for a refusal."""
    s, taps = session("move2", [])
    assert finish_move(s, moves(2)) and taps == [("move_rows", 2, "move_rows2_confirm")]


def test_a_refusal_message_or_another_row_keeps_the_back_out() -> None:
    s, taps = session("move1", ["Charizard can't use its sealed Flamethrower!"])
    assert not finish_move(s, moves(1)) and taps == []
    s, taps = session("move2", [])
    assert not finish_move(s, moves(0)) and not finish_move(s, moves(None)) and taps == []
    s, taps = session("switch1", [])
    assert not finish_move(s, moves(1)) and taps == []


def test_a_list_of_a_later_turn_is_not_ours() -> None:
    """Run 20261204-222454-run battle 3: a move list five turns after our last decision had its row focused; the
    turns in between had played (their messages were read), and the old row was confirmed."""
    s, taps = session("move3", ["Salamence used Dragon Dance!", "Corviknight used Bulk Up!"])
    assert not finish_move(s, moves(3)) and taps == []
    s, taps = session("move3", ["The opposing Corviknight used Roost!"], until=130.0)  # one message, no refusal
    assert not finish_move(s, moves(3)) and taps == []
    s, taps = session("move3", [], until=90.0)  # the decision's turn ended before this list (clock at 100)
    assert not finish_move(s, moves(3)) and taps == []
    s, taps = session("move3", [], until=130.0)  # within the decision's turn: the confirming tap is sent
    assert finish_move(s, moves(3)) and len(taps) == 1


def test_a_second_frame_of_the_list_waits_for_the_retap_to_show() -> None:
    """Run 20261203-093959-tower: two frames 1 s apart both showed Flash Cannon focused; it was tapped twice."""
    s, taps = session("move1", [])
    assert finish_move(s, moves(1)) and len(taps) == 1
    assert finish_move(s, moves(1)) and len(taps) == 1  # handled (no back-out), not tapped again
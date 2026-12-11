"""Taps that never reached the action screen: the log's Back tap ignored by the game, the peek meeting the open log.
A Back tap that works changes nothing; one ignored is tapped again before the decision's taps; taps sent to a
panel still open are not a refusal for Champions Gym."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from pcsa.common import log
from pcsa.common.config import Config
from pcsa.common.types import MoveInfo, Observation, Screen
from pcsa.decide.api import Order
from pcsa.live import handlers
from pcsa.live.fake import Step
from pcsa.live.fake_log import FakeLogBook, LogPage
from pcsa.live.log_reader import first_turn_partial
from pcsa.live.move_peek import refused_moves
from pcsa.phone.log_merge import BattleLog
from pcsa.run.battle_state import BattleRecord
from tests.live.test_turn import START, TURN1, Choose, action_obs
from tests.live.turn_rig import Rig

MOVES = tuple(
    MoveInfo(k, n, (10, 10)) for k, n in enumerate(("Earthquake", "Dragon Claw", "Swords Dance", "Protect"))
)


@pytest.fixture
def events(monkeypatch) -> list[tuple[str, dict]]:
    seen: list[tuple[str, dict]] = []
    monkeypatch.setattr(log, "event", lambda name, **data: seen.append((name, data)))
    monkeypatch.setattr(log, "warning", lambda name, **data: seen.append((name, data)))
    return seen


@pytest.fixture
def rigs():
    made = []
    yield made
    for rig in made:
        rig.close()


def logged(config: Config, tmp_path: Path, rigs, missed_closes: int, visits: list[dict]) -> tuple[Rig, Choose]:
    """A turn whose action screen has the battle log behind View Log; its Back taps ignored `missed_closes` times."""
    book = FakeLogBook({1: LogPage([FakeLogBook.panel_frame((2340, 1080))])}, 1, missed_closes=missed_closes)
    step = Step(Screen.ACTION, {"active_name": "Mamoswine", "move_time": 40}, accept=("fight", "move_rows"),
                advance_on=(), log_book=book)  # fmt: skip
    player = Choose(Order.move(1))
    rig = Rig(config, tmp_path, [step], visits, player, move_peek="when_needed")
    rigs.append(rig)
    book.clock = rig.clock
    return rig, player


DECISION_TAPS = 3  # Fight, then the unfocused row twice (a row tap may resolve to Fight, which it overlaps)


def test_a_back_tap_that_works_sends_the_same_taps_as_before(config: Config, tmp_path: Path, rigs) -> None:
    rig, player = logged(config, tmp_path, rigs, 0, [START])
    captures = rig.device.capture
    seen: list[int] = []
    rig.device.capture = lambda: (seen.append(1), captures())[1]  # type: ignore[method-assign]
    rig.pipeline.action(rig.battle, action_obs(), rig.clock.now())
    taps = rig.taps()
    assert taps[:2] == ["view_log", "log_back"] and len(taps) == 2 + DECISION_TAPS and taps[2] == "fight"
    assert rig.device.rejected == [] and len(seen) == 1  # one capture after the Back tap, nothing else
    assert rig.battle.last_action["delivered"] is True


def test_a_back_tap_ignored_once_is_tapped_again_before_the_decision(
    config: Config, tmp_path: Path, rigs, events
) -> None:
    """Run 20261204-222454-run battle 1 turn 1: the log stayed open, Nasty Plot went to the panel and CG was told
    the game refused it."""
    rig, player = logged(config, tmp_path, rigs, 1, [START, TURN1])
    b = rig.battle
    rig.pipeline.action(b, action_obs(), rig.clock.now())
    taps = rig.taps()
    assert taps[:3] == ["view_log", "log_back", "log_back"] and len(taps) == 3 + DECISION_TAPS
    assert rig.device.rejected == [] and b.last_action["delivered"] is True  # the taps met the action screen
    rig.pipeline.action(b, action_obs(), rig.clock.now())
    second = player.seen[-1]
    assert "refused" not in second.live and "retry" not in second.live and second.hints.refused == ()
    assert not any(name == "tap_not_confirmed" for name, _ in events)


def test_a_slow_visit_whose_one_back_tap_is_ignored_backs_out_before_the_decision(
    config: Config, tmp_path: Path, rigs, events
) -> None:
    """The visit's time is spent before the close, so the close gets no retap; the decision's taps wait for one
    more Back instead of going to the open panel."""
    rig, player = logged(config, tmp_path, rigs, 1, [START])
    collect = rig.pipeline.logs.collect_log

    def slow(b, visit, deadline):
        rig.clock.sleep(29.0)  # past the log's deadline (40 s less the taps, the decision and a peek's time)
        return collect(b, visit, deadline)

    rig.pipeline.logs.collect_log = slow  # type: ignore[method-assign]
    rig.pipeline.action(rig.battle, action_obs(), rig.clock.now())
    taps = rig.taps()
    assert taps[:4] == ["view_log", "log_back", "log_back", "fight"] and len(taps) == 3 + DECISION_TAPS
    assert rig.device.rejected == [] and rig.battle.last_action["delivered"] is True
    assert [d["reached"] for n, d in events if n == "back_to_action"] == [True]
    assert not any(name == "tap_not_confirmed" for name, _ in events)


def test_taps_sent_to_a_log_left_open_are_not_a_refusal(config: Config, tmp_path: Path, rigs, events) -> None:
    """A panel no Back tap closes: the decision's taps wait, backing out again at each reading, and go unseen only
    in the turn's last seconds."""
    rig, player = logged(config, tmp_path, rigs, 10_000, [START, START])  # every Back tap is ignored
    b = rig.battle
    began = rig.clock.now()
    rig.pipeline.action(b, action_obs(), began)
    assert rig.taps()[:7] == ["view_log", *["log_back"] * 6] and len(rig.device.rejected) == DECISION_TAPS
    assert rig.taps()[-DECISION_TAPS:][0] == "fight" and set(rig.taps()[1:-DECISION_TAPS]) == {"log_back"}
    blind = [d for n, d in events if n == "blind_taps"]
    assert blind == [{"battle": 1, "shown": "log"}]
    spent = b.turns[-1]["first_capture_to_last_tap_s"]
    assert 30.0 < spent <= config.agent.timing.max_turn_s  # held to the last seconds, sent before the turn's end
    assert b.last_action["delivered"] is False
    assert [d["why"] for n, d in events if n == "tap_not_confirmed"] == ["the action screen was not shown"]
    rig.device.step.log_book.missed_closes = 0  # Back works again
    rig.pipeline.action(b, action_obs(), rig.clock.now())  # the log is still Turn 1 with the send-outs only
    retry = player.seen[-1]
    assert "refused" not in retry.live and retry.live["retry"] is True
    assert retry.hints.refused == () and not any(e.get("k") == "refused" for e in retry.events)
    assert sum(n == "tap_not_confirmed" for n, _ in events) == 1  # the retry does not mark the same taps again
    record = rig.records()[-1]
    assert record["refused"] == [] and record["same_turn"] is True
    assert record["turn"] == 1  # still the first turn, not turn 2


def test_a_peek_that_meets_the_log_backs_out_and_looks_again(config: Config, tmp_path: Path, rigs, events) -> None:
    """Run 20261204-222454-run battle 1 turn 8: the peek met the open log; the Mega CG chose was dropped."""
    steps = [
        Step(Screen.ACTION, accept=("fight",)),
        Step(Screen.LOG, accept=("log_back",)),
        Step(Screen.ACTION, accept=("fight",)),
        Step(Screen.MOVES, {"moves": MOVES, "mega_available": True}, accept=("move_back",)),
        Step(Screen.ACTION, accept=("fight", "mega", "move_rows"), advance_on=()),
    ]
    player = Choose(Order.move(0, mega=True))
    rig = Rig(config, tmp_path, steps, [{1: ["Go! Garchomp!"]}], player, move_peek="when_needed")
    rigs.append(rig)
    rig.battle.requested = [1, 4, 2]
    rig.pipeline.action(rig.battle, action_obs("Garchomp"), rig.clock.now())
    assert rig.taps()[:5] == ["fight", "log_back", "fight", "move_back", "fight"] and "mega" in rig.taps()
    assert player.seen[0].offer.can_mega_evolve is True and rig.records()[0]["order"].endswith("mega")
    assert [n for n, _ in events if n in ("peek_failed", "peek_retry")] == ["peek_failed", "peek_retry"]
    assert rig.battle.last_action["delivered"] is True


def test_a_second_failed_peek_gives_up(config: Config, tmp_path: Path, rigs, events) -> None:
    steps = [
        Step(Screen.ACTION, accept=("fight",)),
        Step(Screen.LOG, accept=("log_back",)),
        Step(Screen.ACTION, accept=("fight",)),
        Step(Screen.LOG, accept=("log_back",)),
        Step(Screen.ACTION, accept=("fight", "move_rows"), advance_on=()),
    ]
    rig = Rig(config, tmp_path, steps, [{1: ["Go! Garchomp!"]}], Choose(Order.move(0)), move_peek="when_needed")
    rigs.append(rig)
    rig.battle.requested = [1, 4, 2]
    rig.pipeline.action(rig.battle, action_obs("Garchomp"), rig.clock.now())
    assert rig.taps()[:4] == ["fight", "log_back", "fight", "log_back"] and rig.taps()[4] == "fight"
    assert [n for n, _ in events if n in ("peek_failed", "peek_retry")] == [
        "peek_failed",
        "peek_retry",
        "peek_failed",
    ]


def test_a_peek_that_reads_the_list_is_not_repeated(config: Config, tmp_path: Path, rigs, events) -> None:
    steps = [
        Step(Screen.ACTION, accept=("fight",)),
        Step(Screen.MOVES, {"moves": MOVES, "mega_available": True}, accept=("move_back",)),
        Step(Screen.ACTION, accept=("fight", "mega", "move_rows"), advance_on=()),
    ]
    rig = Rig(config, tmp_path, steps, [{1: ["Go! Garchomp!"]}], Choose(Order.move(0)), move_peek="when_needed")
    rigs.append(rig)
    rig.battle.requested = [1, 4, 2]
    rig.pipeline.action(rig.battle, action_obs("Garchomp"), rig.clock.now())
    assert rig.taps()[:3] == ["fight", "move_back", "fight"]
    assert not any(n in ("peek_failed", "peek_retry", "back_out") for n, _ in events)


def test_a_forfeit_in_the_peek_is_not_a_peek_failure(config: Config, tmp_path: Path, rigs, events) -> None:
    steps = [Step(Screen.ACTION, accept=("fight",)), Step(Screen.FORFEIT_MSG), Step(Screen.WAIT)]
    used = ["Move: Mamoswine used Earthquake!"] * 8
    rig = Rig(config, tmp_path, steps, [{1: ["Go! Mamoswine!", *used]}], Choose(Order.move(1)),
              move_peek="when_needed")  # fmt: skip
    rigs.append(rig)
    rig.battle.last_turn = None
    rig.pipeline.action(rig.battle, action_obs(), rig.clock.now())
    assert rig.battle.outcome == "opponent_forfeit" and rig.taps() == ["fight"]
    assert [n for n, _ in events if n in ("peek_failed", "forfeit_in_peek")] == ["forfeit_in_peek"]


def stray_log(messages: list[str], until: float) -> SimpleNamespace:
    """on_stray meeting the open log at clock 100, our last taps at 50 with their turn ending at `until`."""
    battle = SimpleNamespace(finished=False, index=1, last_action={"label": "move2", "turn": 3, "refused": (),
                                                                   "until": until})  # fmt: skip
    reader = SimpleNamespace(since=lambda at: [SimpleNamespace(text=t) for t in messages])
    s = SimpleNamespace(battle=battle, phone=SimpleNamespace(navigator=SimpleNamespace(back_out=lambda obs: None)),
                        turns=SimpleNamespace(midturn=reader, submitted_at=50.0),
                        clock=SimpleNamespace(now=lambda: 100.0))  # fmt: skip
    handlers.on_stray(s, Observation(Screen.LOG, (2340, 1080)))
    return battle


def test_the_log_found_open_after_our_taps_marks_them_undelivered() -> None:
    battle = stray_log([], until=130.0)
    assert battle.last_action["delivered"] is False
    assert refused_moves(battle.last_action, 3, True, False) == ()


def test_a_log_opened_after_our_turn_leaves_our_taps_alone() -> None:
    """The owner opening the log by hand (run 20261204-222454-run battle 3): a turn played since our taps, or their
    turn is over, so a refusal of them still counts."""
    assert "delivered" not in stray_log(["Salamence used Dragon Dance!"], until=130.0).last_action
    assert "delivered" not in stray_log([], until=90.0).last_action


def test_a_refusal_is_read_only_from_delivered_taps() -> None:
    assert refused_moves({"label": "move2", "turn": 3}, 3, True, False) == (2,)  # older records: delivered
    assert refused_moves({"label": "move2", "turn": 3, "delivered": True, "refused": (0,)}, 3, True, False) == (0, 2)
    assert refused_moves({"label": "move2", "turn": 3, "delivered": False, "refused": (0,)}, 3, True, False) == (0,)
    assert refused_moves({"label": "move2", "turn": 3, "delivered": False}, 4, False, False) == ()


def test_the_first_turn_stays_partial_until_a_visit_adds_rows() -> None:
    b = BattleRecord(1, "b", (), BattleLog("b"))
    assert first_turn_partial(b, 1, 1, 2)
    b.start_partial = True
    assert first_turn_partial(b, 2, 1, 0)  # the same send-outs: our taps did not go through
    assert not first_turn_partial(b, 2, 1, 3)  # turn 1 was played
    assert not first_turn_partial(b, 2, 2, 0)
    b.start_partial = False
    assert not first_turn_partial(b, 3, 1, 0)

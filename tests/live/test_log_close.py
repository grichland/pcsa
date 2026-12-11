"""Closing the battle log: a Back tap the game ignores is tapped again while a fresh frame still shows the panel,
within the visit's deadline; a Back tap that works costs one capture and nothing else. No OCR."""

from __future__ import annotations

import random

import pytest

from pcsa.common import log
from pcsa.common.clock import Deadline, FakeClock
from pcsa.common.config import Config, Viewport, load_config
from pcsa.common.types import Screen
from pcsa.live.fake import ScriptedDevice, Step
from pcsa.live.fake_log import FakeLogBook, LogPage
from pcsa.live.log_collector import Collected, LogCollector
from pcsa.live.taps import Executor, TapPolicy
from tests import configs
from tests.conftest import REPO

SIZE = (2340, 1080)
CLOSE_TAPS = configs.section("log").close_taps


@pytest.fixture
def events(monkeypatch) -> list[tuple[str, dict]]:
    seen: list[tuple[str, dict]] = []
    monkeypatch.setattr(log, "event", lambda name, **data: seen.append((name, data)))
    monkeypatch.setattr(log, "warning", lambda name, **data: seen.append((name, data)))
    return seen


class Phone:
    def __init__(self, config: Config, **faults) -> None:
        self.clock = FakeClock()
        self.book = FakeLogBook({1: LogPage([FakeLogBook.panel_frame(SIZE)])}, 1, self.clock, **faults)
        self.device = ScriptedDevice([Step(Screen.ACTION, log_book=self.book)], config.screen, self.clock)
        self.executor = Executor(
            config.screen, Viewport.of_frame(*SIZE), config.agent.taps, TapPolicy(config.screen), random.Random(0)
        )
        self.collector = LogCollector(
            self.executor, self.device, self.clock, config.agent.timing, config.agent.log, None
        )
        self.captures = 0
        capture = self.device.capture

        def counted():
            self.captures += 1
            return capture()

        self.device.capture = counted  # type: ignore[method-assign]

    def opened(self) -> Collected:
        self.collector.tap("view_log")
        self.captures = 0
        return Collected(panel_open=True)


def test_a_back_tap_that_closes_the_log_is_checked_on_one_capture(config: Config) -> None:
    phone = Phone(config)
    out = phone.opened()
    phone.collector.close(out, Deadline.after(phone.clock, 30))
    assert phone.book.taps == ["view_log", "log_back"] and phone.captures == 1
    assert not out.panel_open and [t["closed"] for t in out.close_taps] == [True]


def test_a_back_tap_the_game_ignores_is_tapped_again_until_the_log_closes(config: Config) -> None:
    phone = Phone(config, missed_closes=1)
    out = phone.opened()
    phone.collector.close(out, Deadline.after(phone.clock, 30))
    assert phone.book.taps == ["view_log", "log_back", "log_back"] and not out.panel_open
    assert [t["closed"] for t in out.close_taps] == [False, True]
    rect = phone.executor.rect("log_back")
    assert all(rect.x1 <= t["x"] <= rect.x2 and rect.y1 <= t["y"] <= rect.y2 for t in out.close_taps)


def test_the_retaps_are_bounded_and_stop_at_the_deadline(config: Config) -> None:
    phone = Phone(config, missed_closes=9)
    out = phone.opened()
    phone.collector.close(out, Deadline.after(phone.clock, 30))
    assert phone.book.taps.count("log_back") == CLOSE_TAPS and out.panel_open
    phone = Phone(config, missed_closes=9)
    out = phone.opened()
    phone.collector.close(out, Deadline.after(phone.clock, 0))
    assert phone.book.taps == ["view_log", "log_back"] and out.panel_open  # the visit's time is up: no retap


def test_a_panel_that_never_opened_is_not_tapped(config: Config) -> None:
    phone = Phone(config)
    out = Collected(panel_open=False)
    phone.collector.close(out, Deadline.after(phone.clock, 30))
    assert phone.book.taps == [] and phone.captures == 0 and out.close_taps == []


@pytest.mark.parametrize("missed", [0, 1, 9])
def test_the_visit_records_each_close_tap_and_whether_the_log_is_left_open(
    tmp_path, monkeypatch, events, missed: int
) -> None:
    from tests.live.test_log_pages import Rig

    config = load_config(REPO / "config" / "agent.yaml", ["log.paging.enabled=true"], environ={})
    book = FakeLogBook({6: LogPage([FakeLogBook.panel_frame(SIZE)])}, 6, FakeClock(), missed_closes=missed)
    rig = Rig(config, tmp_path, None, book, last_turn=5)

    def collect(deadline, close=True, on_settled=None) -> Collected:
        rig.reader.collector.tap("view_log")
        return Collected(stop_reason="settled_no_scrollbar", panel_open=True)

    monkeypatch.setattr(rig.reader.collector, "collect", collect)
    info = rig.visit()
    closes = [data for name, data in events if name == "log_close"]
    assert len(closes) == 1 and closes[0]["closed"] is (missed < CLOSE_TAPS)
    assert [t["closed"] for t in closes[0]["taps"]] == ([False] * missed + [True])[:CLOSE_TAPS]
    assert all(isinstance(t["x"], int) and isinstance(t["y"], int) for t in closes[0]["taps"])
    assert info.left_open is (missed >= CLOSE_TAPS)
    visit = next(data for name, data in events if name == "log_visit")
    assert visit["warnings"] == []  # the merge's warnings travel with the visit

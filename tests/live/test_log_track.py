"""The battle log's scrollbar on a phone whose thumb stops short of the strip's top, and a timer box or an Android
notification over a view."""

from __future__ import annotations

import numpy as np

from pcsa.live import log_collector as lc
from pcsa.phone import log_panel as lp
from pcsa.phone.ocr import REFERENCE
from tests import configs

LOG = configs.section("log")


def panel_with_thumb(top: int, bottom: int) -> np.ndarray:
    frame = np.zeros((REFERENCE[1], REFERENCE[0], 3), np.uint8)
    left, _, right, _ = lp.SCROLLBAR
    frame[top : bottom + 1, left:right] = 235
    return frame


def test_the_page_top_is_where_the_profile_says_the_track_starts() -> None:
    """The moto g play's thumb stops at y 150 (run 20261202-202826-tower); the strip starts at 134."""
    frame = panel_with_thumb(150, 578)
    assert lp.scrollbar(frame)[2] is False  # the reference phone's track: 16 px below its top
    position, _, at_top, at_bottom, present = lp.scrollbar(frame, 16)
    assert (position, at_top, at_bottom, present) == (0.0, True, False, True)
    assert lp.scrollbar(panel_with_thumb(165, 593), 16)[2] is False


def test_a_settling_view_under_a_timer_box_waits_for_the_box_to_go(monkeypatch) -> None:
    shown = {"box": True}
    monkeypatch.setattr(lp, "has_overlay", lambda frame: frame is not None and shown["box"] and frame.any())
    monkeypatch.setattr(lp, "has_notice", lambda frame: False)
    state, out = lc._Climb(), lc.Collected()
    state.previous, state.previous_index = np.ones((2, 2)), 3
    for wait in range(1, LOG.overlay_waits + 1):
        assert lc.LogCollector._overlay_wait(np.ones((2, 2)), state.previous, 3 + wait, state, out, LOG)
        assert state.previous_index == 3 + wait and out.events[-1] == {"capture": 3 + wait, "overlay_wait": wait}
    assert not lc.LogCollector._overlay_wait(np.ones((2, 2)), state.previous, 9, state, out, LOG)  # waits are spent
    shown["box"] = False
    assert not lc.LogCollector._overlay_wait(np.ones((2, 2)), np.ones((2, 2)), 10, lc._Climb(), lc.Collected(), LOG)


def test_an_android_notification_over_the_log_is_waited_out_longer(monkeypatch) -> None:
    """Run 20261203-092229-tower: "Update complete" covered turn 4's first row, which read as "Update: cmplete y"."""
    frame = np.zeros((REFERENCE[1], REFERENCE[0], 3), np.uint8)
    frame[300:340, 900:960] = 240  # a line of log text: light, but nowhere near a solid pill
    assert not lp.has_notice(frame)
    frame[112:248, 560:1420] = 238  # the notification's pill
    assert lp.has_notice(frame)
    monkeypatch.setattr(lp, "has_overlay", lambda frame: False)
    state, out = lc._Climb(), lc.Collected()
    waits = [lc.LogCollector._overlay_wait(frame, None, i, state, out, LOG) for i in range(LOG.notice_waits + 1)]
    assert waits == [True] * LOG.notice_waits + [False] and LOG.notice_waits > LOG.overlay_waits
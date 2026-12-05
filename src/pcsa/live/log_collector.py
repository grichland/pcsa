"""Open the battle log, capture the bottom view once settled, climb toward older entries, stop at a budget.

Only pixel checks run between captures; the caller reads the text (`on_settled` hands it each view as soon as a
second capture confirms it, so the reading can run while the climb goes on). Running out of budget leaves the start
uncaptured, which the merge reports. A page reached with the heading arrows is collected the same way; one that
shows its top first is descended instead.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from pcsa.common.clock import Clock, Deadline
from pcsa.common.config import DragConfig, LogCollectConfig, TimingConfig, Viewport
from pcsa.common.errors import Transient
from pcsa.common.types import Screen
from pcsa.live.device import InputDevice as Device
from pcsa.live.taps import Executor, Tap
from pcsa.phone import log_panel as lp
from pcsa.phone.adb import Frame
from pcsa.phone.ocr import REFERENCE
from pcsa.phone.screens import to_reference


@dataclass
class Collected:
    frames: list[Frame] = field(default_factory=list)
    rejected: list[int] = field(default_factory=list)  # indices still animating or covered
    unsettled: list[int] = field(default_factory=list)  # kept, but no second capture confirmed them
    stop_reason: str = ""
    seconds: float = 0.0
    events: list[dict] = field(default_factory=list)
    panel_open: bool = False
    last_scroll: float | None = None
    close_taps: list[dict] = field(default_factory=list)  # each Back tap's reference x, y and whether it closed

    def kept(self) -> list[tuple[int, Frame]]:
        return [(i, f) for i, f in enumerate(self.frames) if i not in self.rejected]


class LogCollector:
    def __init__(  # noqa: PLR0913 (the phone, its clock and settings, and the profile's viewport and log track)
        self,
        executor: Executor,
        device: Device,
        clock: Clock,
        timing: TimingConfig,
        config: LogCollectConfig,
        viewport: Viewport | None,
        track_top: int = 0,
    ) -> None:
        self.executor = executor
        self.device = device
        self.clock = clock
        self.timing = timing
        self.config = config
        self.viewport = viewport  # the device profile's: a frame is cropped to it before reading
        self.track_top = track_top  # the device profile's log_track_top
        self._on_settled: Callable[[int, Frame], None] | None = None

    def _drag_pixels(self, drag: DragConfig) -> tuple[int, int, int]:
        rng = self.executor.rng
        x = rng.uniform(*drag.x) * REFERENCE[0]
        y1, y2 = rng.uniform(*drag.y_start) * REFERENCE[1], rng.uniform(*drag.y_end) * REFERENCE[1]
        dx, dy1 = self.executor.to_device(x, y1)
        _, dy2 = self.executor.to_device(x, y2)
        return dx, dy1, dy2

    def _tap(self, name: str, out: Collected) -> None:
        self.tap(name)
        out.events.append({"tap": name})

    def tap(self, name: str) -> Tap:
        """One tap on a log control (view_log from the action screen, the rest on the log panel)."""
        tap = self.executor.point(name)
        self.executor.execute(
            [tap], Screen.ACTION if name == "view_log" else Screen.LOG, self.device, self.clock, 0.0
        )
        return tap

    def close(self, out: Collected, deadline: Deadline | None = None) -> None:
        """Back from the open panel. A fresh frame after the settle tells whether it closed; while it still shows,
        Back again (at most CLOSE_TAPS in all, never past `deadline`). No tap when the panel is not open."""
        while out.panel_open and len(out.close_taps) < CLOSE_TAPS:
            if out.close_taps and deadline is not None and deadline.expired():
                break
            tap = self.tap("log_back")
            out.events.append({"tap": "log_back"})
            self.clock.sleep(self.timing.back_settle_s)
            out.panel_open = self._panel_shown() and self._panel_shown(CLOSE_RECHECK_S)
            out.close_taps.append({"x": tap.rx, "y": tap.ry, "closed": not out.panel_open})

    def _panel_shown(self, wait_s: float = 0.0) -> bool:
        """The log panel on a fresh capture; a capture that fails counts as closed (as before the check)."""
        self.clock.sleep(wait_s)
        try:
            frame = self.device.capture()
        except Transient:
            return False
        return lp.is_log_panel(to_reference(frame.image, self.viewport))

    def collect(
        self,
        deadline: Deadline,
        *,
        close: bool = True,
        opened: bool = False,
        seconds_max: float | None = None,
        on_settled: Callable[[int, Frame], None] | None = None,
    ) -> Collected:
        """Capture the bottom view until settled, climb while the budget allows, confirm the top. `opened`: the
        panel already shows the page to collect (a page reached with the arrows); it may show its top first."""
        started = self.clock.now()
        out = Collected(panel_open=opened)
        self._on_settled = on_settled
        budget = Deadline.after(self.clock, seconds_max or self.config.seconds_max).earliest(deadline)
        if budget.expired():
            out.stop_reason = "deadline"
            return out
        if not opened:
            self._tap("view_log", out)
            self.clock.sleep(self.timing.log_open_settle_s)
        state = _Climb(may_descend=opened)
        while len(out.frames) < self.config.captures_max:
            if budget.expired():
                out.stop_reason = "deadline"
                break
            frame = self.device.capture()
            out.frames.append(frame)
            index = len(out.frames) - 1
            normalized = to_reference(frame.image, self.viewport)
            if not self._panel_ok(normalized, index, state, out):
                if out.stop_reason:
                    break
                self.clock.sleep(self.timing.log_swipe_settle_s)
                continue
            if self._step(normalized, index, state, out):
                break
            if len(out.frames) >= self.config.captures_max:
                out.stop_reason = "max_captures"
                break
            if state.name == "climb":
                x, y1, y2 = self._drag_pixels(self.config.drag)
                y1, y2 = (y2, y1) if state.down else (y1, y2)
                self.device.drag(x, y1, y2, self.config.drag.steps, self.config.drag.hold_s)
                out.events.append({"drag": [x, y1, y2]})
            self.clock.sleep(self.timing.log_swipe_settle_s)
        if (
            state.previous_index is not None
            and state.previous_index not in out.rejected
            and out.stop_reason not in ("top_confirmed", "bottom_confirmed", "settled_no_scrollbar")
        ):
            out.unsettled.append(state.previous_index)  # kept only when its rows join the others
        if close:
            self.close(out, budget)
        out.seconds = self.clock.now() - started
        return out

    def _panel_ok(self, normalized: np.ndarray, index: int, state: _Climb, out: Collected) -> bool:
        """False when this capture cannot be read (panel closed). A timer box over the log is read through: rows
        under it are marked covered by the reader and never count alone."""
        if not lp.is_log_panel(normalized):
            out.panel_open = False
            state.missing_panel += 1
            out.rejected.append(index)  # compared with the one before this
            out.events.append({"capture": index, "state": state.name, "result": "panel_not_open"})
            if state.missing_panel >= 2:
                out.stop_reason = "panel_not_open"
            return False
        out.panel_open = True
        state.missing_panel = 0
        if lp.has_timer_overlay(normalized):
            out.events.append(
                {"capture": index, "state": state.name, "timer_overlay": round(lp.timer_overlay_ratio(normalized), 3)}
            )
        return True

    def _step(self, normalized: np.ndarray, index: int, state: _Climb, out: Collected) -> bool:
        """Advance the bottom/climb/top state machine; True when collection is finished."""
        thumb = None
        try:
            position, thumb, at_top, at_bottom, present = lp.scrollbar(normalized, self.track_top)
            out.last_scroll = position
        except ValueError as error:
            at_top, at_bottom, present = False, False, False
            out.events.append({"capture": index, "scrollbar_error": str(error)})
        # A thumb that does not move between captures is a page that does not move: after a drag, the end of the
        # page. The thumb's track does not reach the strip's ends on every phone (the moto g play's top is 16 px
        # lower), and the arena animates through the panel, so a still page does not always compare as the same.
        still = present and thumb is not None and _same_thumb(state.thumb, thumb) and _near_end(thumb, state.down)
        state.thumb = thumb if present else None
        if state.name == "climb" and still:
            at_top, at_bottom = (False, True) if state.down else (True, False)
        if state.name == "bottom" and state.may_descend and present and at_top and not at_bottom:
            state.down = True  # the page opened at its top: collect it downwards
        edge = at_bottom if state.down else at_top
        same = state.previous is not None and lp.same_viewport(state.previous, normalized)
        out.events.append(
            {"capture": index, "state": state.name, "scrollbar": present, "at_top": at_top, "same_as_prev": same,
             "thumb_still": still}
        )  # fmt: skip
        if state.name in ("bottom", "page", "top"):
            return self._settle(normalized, index, state, out, same or (state.name == "top" and still), edge, present)
        if still and self._overlay_wait(normalized, None, index, state, out):
            return False
        if still:  # the drag moved nothing: this view is the edge of the page
            if self._on_settled is not None:
                self._on_settled(index, out.frames[index])
            out.stop_reason = "bottom_confirmed" if state.down else "top_confirmed"
            return True
        if same:
            out.rejected.append(index)  # the drag had no effect: retry it
            out.events.append({"capture": index, "no_movement": True})
            return False
        state.name = "top" if edge else "page"
        state.previous, state.previous_index = normalized, index
        return False

    def _settle(  # noqa: PLR0913 (one capture: the view, where, the state, the record, and what the step measured)
        self,
        normalized: np.ndarray,
        index: int,
        state: _Climb,
        out: Collected,
        settled: bool,
        edge: bool,
        present: bool,
    ) -> bool:
        """A view that settles (the same twice) is read; True when it was the last one to collect."""
        if not settled:
            if state.previous_index is not None and state.previous_index not in out.rejected:
                out.rejected.append(state.previous_index)
            state.previous, state.previous_index = normalized, index
            return False
        if self._overlay_wait(normalized, state.previous, index, state, out):
            return False
        out.rejected.append(index)  # a duplicate of a settled frame
        if self._on_settled is not None and state.previous_index is not None:
            self._on_settled(state.previous_index, out.frames[state.previous_index])
        if state.name == "top" or not present or edge:
            end = "bottom_confirmed" if state.down else "top_confirmed"
            out.stop_reason = end if present else "settled_no_scrollbar"
            return True
        state.name = "climb"
        state.previous, state.previous_index = normalized, None
        return False

    @staticmethod
    def _overlay_wait(
        normalized: np.ndarray, previous: np.ndarray | None, index: int, state: _Climb, out: Collected
    ) -> bool:
        """True while a timer box (or an Android notification, waited out longer) covers rows of a view about to be
        taken: capture again (a few times) instead,
        so a page read once (a back-paged turn, a short log) is not read through the box. The box goes in ~1 s."""
        frames = [normalized] if previous is None else [normalized, previous]
        notice = any(lp.has_notice(f) for f in frames)
        shown = notice or any(lp.has_overlay(f) for f in frames)
        if not shown or state.overlay_waits >= (NOTICE_WAITS if notice else OVERLAY_WAITS):
            return False
        state.overlay_waits += 1
        if state.previous_index is not None and state.previous_index not in out.rejected:
            out.rejected.append(state.previous_index)
        state.previous, state.previous_index = normalized, index
        out.events.append({"capture": index, "overlay_wait": state.overlay_waits})
        return True


CLOSE_TAPS = 3  # Back taps while a fresh frame still shows the panel (about 1 in 4 did not close it on one phone)
CLOSE_RECHECK_S = 0.3  # a second frame before tapping again: one frame may lag the close
OVERLAY_WAITS = 4  # captures a settling view may wait for a timer box to go
NOTICE_WAITS = 10  # an Android notification stays ~5 s (run 20261203-092229-tower: "Update complete" over a row)
THUMB_STILL_PX = 2
THUMB_END_PX = 30  # a thumb this close to its track's end may be at it (the moto g play's top is 16 px short)


def _near_end(thumb: tuple[int, int], down: bool) -> bool:
    """A still thumb ends the page only near the end it climbs to; elsewhere the drag did not take and is retried."""
    return lp.SCROLLBAR[3] - thumb[1] <= THUMB_END_PX if down else thumb[0] - lp.SCROLLBAR[1] <= THUMB_END_PX


def _same_thumb(before: tuple[int, int] | None, after: tuple[int, int]) -> bool:
    return before is not None and all(abs(a - b) <= THUMB_STILL_PX for a, b in zip(before, after, strict=True))


@dataclass
class _Climb:
    name: str = "bottom"  # the first settled view; "top" is the far edge (the bottom when descending)
    previous: np.ndarray | None = None
    previous_index: int | None = None
    missing_panel: int = 0
    may_descend: bool = False
    down: bool = False
    thumb: tuple[int, int] | None = None  # the scrollbar thumb at the last capture
    overlay_waits: int = 0

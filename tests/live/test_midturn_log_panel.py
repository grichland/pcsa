"""The mid-turn reader skips a frame only when the battle log really covers the message box: `is_log_panel` alone took
the dark violet arena for the log on about 1 battle-message frame in 3, and "Pelipper fainted!" (run
20261204-171101-run battle 1 turn 3, frame 00080) and "The opposing Milotic used Dragon Tail!" (run
20261204-172904-run frame 00042) were never read. A forced decision waits for the reader to reach the frames already
decoded."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import cv2
import numpy as np
import pytest

from pcsa.common import paths
from pcsa.common.clock import Clock
from pcsa.common.config import Viewport
from pcsa.live import midturn
from pcsa.phone.screens import to_reference
from tests.live.test_midturn_text import frame

RUNS = paths.repo_root() / "output" / "runs"
MOTO = Viewport(x=22, y=0, w=1560, h=720)  # config/devices/moto_g_play_-_2026.yaml


def arena(header_v: int) -> np.ndarray:
    """A reference frame with a violet band where the log's header sits, at brightness `header_v`."""
    image = np.full((1080, 2340, 3), 30, np.uint8)
    violet = cv2.cvtColor(np.full((1, 1, 3), (125, 150, header_v), np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
    image[30:110, 400:1950] = violet
    return image


def ruled(image: np.ndarray) -> np.ndarray:
    for y in (250, 384, 518, 652, 786):  # the log's row separators, a row (134 px) apart
        image[y : y + 2, 390:1880] = 120
    return image


def test_a_dark_violet_arena_is_not_the_log() -> None:
    dark = arena(90)  # the arena behind run 20261204-171101-run's battle messages (header V 80-132)
    assert midturn.lp.is_log_panel(dark)  # the old check: the message was skipped
    assert not midturn.log_open(dark)
    assert not midturn.log_open(ruled(arena(90)))  # a ruled-looking stage is still dark
    assert not midturn.log_open(arena(176))  # lit violet without the log's rows: a transition wipe


def test_the_open_log_is_the_log() -> None:
    assert midturn.log_open(ruled(arena(176)))  # the log's header (V 173-179) over ruled rows


def test_a_message_over_the_dark_arena_is_read() -> None:
    image = arena(90)
    x1, y1, x2, y2 = midturn.MESSAGE_BOX
    image[y1:y2, x1:x2] = frame("Pelipper fainted!", 0)
    reader = midturn.MidTurnReader(
        lambda at: [], None, lambda crop: ("Pelipper fainted!", 0.97), cast(Clock, SimpleNamespace(now=lambda: 0.0))
    )
    box = reader._box(image)
    reader._look(box, 1.0, image)
    reader._look(box, 2.0, image)
    assert [m.text for m in reader.messages] == ["Pelipper fainted!"]


def real(path: Path) -> np.ndarray:
    if not path.is_file():
        pytest.skip(f"{path.name} is a local run capture (kept out of the repo)")
    image = cv2.imread(str(path))
    assert image is not None
    return to_reference(image, MOTO)


def test_real_frames_of_run_20261204_171101() -> None:
    run = RUNS / "20261204-171101-run"
    fainted = real(run / "frames" / "00080-poll-wait.jpg")  # "Pelipper fainted!" over the arena
    assert midturn.lp.is_log_panel(fainted) and not midturn.log_open(fainted)
    assert midturn.log_open(real(run / "battle-1" / "log-frames" / "visit02-0.png"))


class Frames:
    """A stream whose frames the test adds while the reader's thread runs."""

    def __init__(self) -> None:
        self.frames: list[SimpleNamespace] = []
        self.lock = threading.Lock()

    def __call__(self, after: float) -> list:
        with self.lock:
            return [f for f in self.frames if f.at > after]


def test_a_forced_decision_waits_for_the_reader_to_reach_the_stream(monkeypatch) -> None:
    monkeypatch.setattr(midturn.lp, "is_log_panel", lambda image: False)
    image = np.full((1080, 2340, 3), 30, np.uint8)
    x1, y1, x2, y2 = midturn.MESSAGE_BOX
    image[y1:y2, x1:x2] = frame("Pelipper fainted!", 0)
    clock = SimpleNamespace(t=0.0)
    clock.now = lambda: clock.t
    stream = Frames()
    reader = midturn.MidTurnReader(stream, None, lambda crop: ("Pelipper fainted!", 0.97), cast(Clock, clock))
    reader.start()
    try:
        with stream.lock:  # shown just before the replacement screen, not yet looked at
            stream.frames += [SimpleNamespace(image=image, at=1.0), SimpleNamespace(image=image, at=1.05)]
        clock.t = 2.0
        assert [m.text for m in reader.caught_up(0.0)] == ["Pelipper fainted!"]
    finally:
        reader.stop()


def test_the_wait_is_bounded(monkeypatch) -> None:
    monkeypatch.setattr(midturn, "CATCH_UP_S", 0.06)
    stream = Frames()
    stream.frames.append(SimpleNamespace(image=None, at=1.0))  # never looked at: the thread is stuck
    reader = midturn.MidTurnReader(stream, None, lambda crop: None, cast(Clock, SimpleNamespace(now=lambda: 2.0)))
    reader.done_at = 0.0
    reader.thread = cast(threading.Thread, SimpleNamespace(is_alive=lambda: True))
    assert reader.caught_up(0.0) == []

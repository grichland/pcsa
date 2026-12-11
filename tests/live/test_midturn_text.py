"""The mid-turn reader reads a message when its letters hold still, whatever moves behind the translucent box: a
send-out animation kept the whole crop changing and "Go! Greninja!" / "niss sent out Archaludon!" were never read
(runs 20261204-150507-run, -151740-run, -153645-run)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import cv2
import numpy as np
import pytest

from pcsa.common.clock import Clock
from pcsa.live import midturn

IMAGE = np.zeros((1080, 1920, 3), np.uint8)


def frame(text: str, shift: int) -> np.ndarray:
    """The message box: `text` in white over a dark background moved by `shift` (stripes, never white)."""
    x = np.arange(1380)
    stripes = (60 + 60 * np.sin((x + shift * 37) / 23.0)).astype(np.uint8)
    box = np.repeat(np.repeat(stripes[None, :, None], 130, axis=0), 3, axis=2).copy()
    box[:, :, 0] = np.roll(box[:, :, 0], shift * 11, axis=1)  # colours move too
    cv2.putText(box, text, (40, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
    return box


@pytest.fixture
def reader(monkeypatch):
    monkeypatch.setattr(midturn.lp, "is_log_panel", lambda image: False)
    shown = {"text": ""}
    calls: list[str] = []

    def line(crop):
        calls.append(shown["text"])
        return shown["text"], 0.99

    r = midturn.MidTurnReader(lambda at: [], None, line, cast(Clock, SimpleNamespace(now=lambda: 0.0)))
    return r, shown, calls


def test_a_message_over_a_moving_background_is_read_once(reader) -> None:
    r, shown, calls = reader
    shown["text"] = "Go! Greninja!"
    for i in range(12):
        box = frame(shown["text"], i)
        if i:  # the whole crop never settles (the old reader's 8.0 counted every frame a new message)
            assert float(np.mean(cv2.absdiff(box, frame(shown["text"], i - 1)))) >= 8.0
        r._look(box, float(i), IMAGE)
    assert [m.text for m in r.messages] == ["Go! Greninja!"]
    assert len(calls) == 1  # read once, not on every frame of the animation


def test_the_next_message_is_read_too(reader) -> None:
    r, shown, _ = reader
    for n, text in enumerate(["niss withdrew Whimsicott!", "niss sent out Archaludon!"]):
        shown["text"] = text
        for i in range(4):
            r._look(frame(text, 10 * n + i), float(10 * n + i), IMAGE)
    assert [m.text for m in r.messages] == ["niss withdrew Whimsicott!", "niss sent out Archaludon!"]


def test_typing_text_is_kept_only_when_whole(reader) -> None:
    r, shown, _ = reader
    whole, at = "Zangoose fainted!", 0.0
    for n in range(4, len(whole) + 1):
        shown["text"] = whole[:n]
        for _ in range(2):  # each letter held for two frames: a still frame mid-typing
            at += 1.0
            r._look(frame(shown["text"], int(at)), at, IMAGE)
    assert [m.text for m in r.messages] == [whole]


def test_a_half_typed_message_ending_in_a_stop_is_replaced_by_the_whole(reader) -> None:
    r, shown, _ = reader
    for n, text in enumerate(["Zangoose's Defense and Sp.", "Zangoose's Defense and Sp. Def fell!"]):
        shown["text"] = text
        for i in range(3):
            r._look(frame(text, 5 * n + i), float(5 * n + i), IMAGE)
    assert [m.text for m in r.messages] == ["Zangoose's Defense and Sp. Def fell!"]


def test_letter_masks_ignore_a_pixel_of_shimmer() -> None:
    a = midturn.text_mask(frame("It's super effective!", 0))
    b = np.roll(a, 1, axis=1)  # every letter a pixel over: compression, not a new message
    assert a.any() and not midturn.text_moved(a, b)
    assert midturn.text_moved(a, midturn.text_mask(frame("It's not very effective.", 0)))


def small_frame(stop: bool, shift: int) -> np.ndarray:
    """A long line in game-sized letters whose last mark is a 3x3 ".": 9 px, under the moved threshold."""
    box = frame("", shift)
    cv2.putText(box, "The opposing Golisopod's attack fell", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (255, 255, 255), 2, cv2.LINE_AA)  # fmt: skip
    if stop:
        box[76:79, 700:703] = 255
    return box


def test_a_final_stop_after_a_pause_is_read(reader) -> None:
    """Run 20261204-153645-run stills: a line read without its last "!" (45-68 px) or "." (11-13 px), then whole, was
    never read again, its pixels under the threshold; the letters' blob count tells them apart."""
    r, shown, _ = reader
    at = 0.0
    for stop, n in ((False, 3), (True, 5)):
        shown["text"] = "The opposing Golisopod's attack fell" + ("." if stop else "")
        for _ in range(n):
            at += 1.0
            r._look(small_frame(stop, int(at)), at, IMAGE)
    assert not midturn.text_moved(midturn.text_mask(small_frame(True, 0)), midturn.text_mask(small_frame(False, 0)))
    assert [m.text for m in r.messages] == ["The opposing Golisopod's attack fell."]


def test_white_things_moving_behind_the_text_do_not_hold_it_back(reader) -> None:
    """Run 20261204-153645-run frames 00093, 00100, 00252: a white Pokemon behind the box joins letters, and white
    dots of letter size come and go off the line. Only blobs on the line count."""
    r, shown, calls = reader
    shown["text"] = "Go! Greninja!"
    rng = np.random.default_rng(3)
    for i in range(12):
        box = frame(shown["text"], i)
        cv2.circle(box, (60 + 90 * i, 70), 34, (255, 255, 255), -1)  # crosses the text, then passes it
        for _ in range(25):  # sparkles above and below the line
            y = int(rng.choice([int(rng.integers(0, 12)), int(rng.integers(112, 125))]))
            x = int(rng.integers(0, 1370))
            box[y : y + 4, x : x + 4] = 255
        r._look(box, float(i), IMAGE)
    assert [m.text for m in r.messages] == ["Go! Greninja!"]
    assert len(calls) == 1

"""Battle messages read from the scrcpy stream between action screens ("mid-turn"), for the decisions taken before
the turn's log page can be read: a replacement after a faint or a pivot move (U-turn, Volt Switch).

A thread watches the stream's new frames, crops the battle-message box, and when the box has changed and then holds
still for one more frame, reads it with the recognition-only OCR engine (milliseconds, not the full-frame read). The
messages are kept in order with the time they were read. Only what the game wrote is kept; nothing is inferred.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from pcsa.common import log
from pcsa.common.clock import Clock
from pcsa.common.config import Viewport
from pcsa.phone import log_panel as lp
from pcsa.phone.fields import battle_message_outcome
from pcsa.phone.ocr import REFERENCE
from pcsa.phone.screens import to_reference

MESSAGE_BOX = (420, 760, 1800, 890)  # reference frame: the "battle message" rule's region (phone/fields.py)
CHANGED = 8.0  # mean absolute difference (0-255) between two crops that counts as a new message
STILL = 3.0  # ... and below this the box has settled
SCAN_S = 0.1
MIN_CONFIDENCE = 0.93  # live reads at 0.85-0.89 had dropped letters ("damaged b therecoil")
MIN_LETTERS = 6
MESSAGE_END = ("!", ".", "?")  # every game message ends so; of 2652 read, the 30 distinct others were all junk
WHITE = 200  # the message's letters are white; a channel minimum above this is text
GLYPH_MAX_H, GLYPH_MAX_W, GLYPH_MIN_AREA = 48, 70, 4  # a letter's blob (reference px); the court's lines are larger
PAD_X, PAD_Y = 12, 10


def text_crop(box: np.ndarray) -> np.ndarray | None:
    """The message line cut tightly from the box: the recognition model misreads a wide strip of background."""
    white = (box.min(axis=2) > WHITE).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=8)
    glyphs = [
        i for i in range(1, count)
        if stats[i, 3] <= GLYPH_MAX_H and stats[i, 2] <= GLYPH_MAX_W and stats[i, 4] >= GLYPH_MIN_AREA
    ]  # fmt: skip
    if len(glyphs) < MIN_LETTERS:
        return None
    tall = float(np.median([stats[i, 3] for i in glyphs]))
    glyphs = [i for i in glyphs if stats[i, 3] >= 0.3 * tall]
    x1, x2 = min(stats[i, 0] for i in glyphs), max(stats[i, 0] + stats[i, 2] for i in glyphs)
    y1, y2 = min(stats[i, 1] for i in glyphs), max(stats[i, 1] + stats[i, 3] for i in glyphs)
    return box[max(0, y1 - PAD_Y) : y2 + PAD_Y, max(0, x1 - PAD_X) : x2 + PAD_X]


FORFEIT = re.compile(r"ended due to a forfeit", re.IGNORECASE)


def forfeit_since(reader: MidTurnReader | None, at: float) -> bool:
    """The forfeit message read after `at` (run 20261203-142038-tower: read while the log was open; the peek's
    Fight tap then landed on the ended battle)."""
    return reader is not None and any(FORFEIT.search(m.text) for m in reader.since(at))


def outcome_since(reader: MidTurnReader | None, at: float) -> str | None:
    """Win or loss from the last outcome message read after `at`: run 20261203-093959-tower read "The battle has ended
    due to a forfeit." and "You defeated Y!" while our last taps went in, and the next screen was the rewards."""
    for message in reversed(reader.since(at) if reader is not None else []):
        if hint := battle_message_outcome(message.text):
            return hint
    return None


@dataclass(frozen=True)
class Message:
    at: float
    text: str
    confidence: float


class MidTurnReader:
    """Reads battle messages off the stream on its own thread; `since(t)` gives the messages read after t."""

    def __init__(self, frames: Callable[[float], list], viewport: Viewport | None, line: Callable, clock: Clock):
        self.frames, self.viewport, self.line, self.clock = frames, viewport, line, clock
        self.messages: list[Message] = []
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        self.thread: threading.Thread | None = None
        self.seen_at = clock.now()
        self.previous: np.ndarray | None = None
        self.pending = False  # the box changed and has not been read since

    def start(self) -> None:
        if self.thread is None:
            self.thread = threading.Thread(target=self._loop, name="pcsa-midturn", daemon=True)
            self.thread.start()

    def stop(self) -> None:
        self.stopped.set()

    def since(self, at: float) -> list[Message]:
        with self.lock:
            return [m for m in self.messages if m.at > at]

    def _box(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        vp = self.viewport or Viewport(x=0, y=0, w=w, h=h)
        sx, sy = vp.w / REFERENCE[0], vp.h / REFERENCE[1]
        x1, y1, x2, y2 = MESSAGE_BOX
        crop = image[round(vp.y + y1 * sy) : round(vp.y + y2 * sy), round(vp.x + x1 * sx) : round(vp.x + x2 * sx)]
        return cv2.resize(crop, (x2 - x1, y2 - y1), interpolation=cv2.INTER_CUBIC)

    def _loop(self) -> None:
        while not self.stopped.wait(SCAN_S):  # waits on the event, not the clock: a test's clock is not moved
            try:
                for frame in self.frames(self.seen_at):
                    self.seen_at = frame.at
                    self._look(self._box(frame.image), frame.at, frame.image)
            except Exception as error:  # noqa: BLE001 (a reader failure must never stop the turn; it is logged)
                log.warning("midturn_error", error=f"{type(error).__name__}: {error}")

    def _look(self, box: np.ndarray, at: float, image: np.ndarray) -> None:
        if self.previous is None:
            self.previous, self.pending = box, True
            return
        diff = float(np.mean(cv2.absdiff(box, self.previous)))
        self.previous = box
        if diff >= CHANGED:
            self.pending = True
            return
        if not self.pending or diff > STILL:
            return
        self.pending = False
        if lp.is_log_panel(to_reference(image, self.viewport)):
            return  # the log panel covers the message box: its rows are read by the log reader
        crop = text_crop(box)
        found = self.line(crop) if crop is not None else None
        if not found:
            return
        text, confidence = found
        if confidence < MIN_CONFIDENCE or sum(c.isalpha() for c in text) < MIN_LETTERS:
            return
        if not text.rstrip().endswith(MESSAGE_END):
            return  # half-drawn, an ability pop-up, or Android over the game ("& video transfer", run 96)
        with self.lock:
            if self.messages and self.messages[-1].text == text:
                return
            self.messages.append(Message(at, text, confidence))
        log.event("midturn_message", text=text, confidence=round(confidence, 3))

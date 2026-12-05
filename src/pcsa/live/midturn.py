"""Battle messages read from the scrcpy stream between action screens ("mid-turn"), for the decisions taken before
the turn's log page can be read: a replacement after a faint or a pivot move (U-turn, Volt Switch).

A thread watches the stream's new frames, crops the battle-message box, and when the box's TEXT (its white letters)
has changed and then holds still for one more frame, reads it with the recognition-only OCR engine (milliseconds, not
the full-frame read). The box is translucent: a send-out animation behind it keeps the whole crop moving, and a reader
waiting for the crop to settle missed "Go! Greninja!" and "niss sent out Archaludon!" (runs 20261204-150507-run,
-151740-run, -153645-run). The messages are kept in order with the time they were read. Only what the game wrote is
kept; nothing is inferred.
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
TEXT_STILL = 0.02  # letter pixels that may differ between two frames of one message (a share of the letters) ...
TEXT_NOISE_PX = 12  # ... or at least this many (the stream's compression around the letters)
SCAN_S = 0.1
MIN_CONFIDENCE = 0.93  # live reads at 0.85-0.89 had dropped letters ("damaged b therecoil")
MIN_LETTERS = 6
MESSAGE_END = ("!", ".", "?")  # every game message ends so; of 2652 read, the 30 distinct others were all junk
WHITE = 200  # the message's letters are white; a channel minimum above this is text
GLYPH_MAX_H, GLYPH_MAX_W, GLYPH_MIN_AREA = 48, 70, 4  # a letter's blob (reference px); the court's lines are larger
PAD_X, PAD_Y = 12, 10
PANEL_HEADER = (500, 42, 1850, 94)  # reference frame: the log panel's header bar (phone/log_panel.is_log_panel)
VIOLET_HUE, VIOLET_SAT = (105, 145), 65  # log_panel.is_log_panel's violet (OpenCV hue, saturation)
PANEL_BRIGHT, PANEL_LIT_SHARE = 140, 0.6  # its violet is lit (V 173-179, 0.74 of the bar); the arena's is dark
PANEL_SEPARATORS = 2  # the open log's rows are ruled (3-7 lines in 618 log frames; 0-6 behind battle messages)
CATCH_UP_S, CATCH_UP_POLL_S = 0.5, 0.02  # how long a decision waits for the reader to reach its frames


def _glyphs(box: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """The white blobs of letter size on the message's line: component labels, their stats, and the letters' labels.
    Blobs more than a letter's height off the line's middle are background (white dots at the box's top edge in run
    20261204-153645-run frames 00100 and 00252)."""
    white = (box.min(axis=2) > WHITE).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=8)
    glyphs = [
        i for i in range(1, count)
        if stats[i, 3] <= GLYPH_MAX_H and stats[i, 2] <= GLYPH_MAX_W and stats[i, 4] >= GLYPH_MIN_AREA
    ]  # fmt: skip
    if glyphs:
        middle = float(np.median([stats[i, 1] + stats[i, 3] / 2 for i in glyphs]))
        tall = float(np.median([stats[i, 3] for i in glyphs]))
        glyphs = [i for i in glyphs if abs(stats[i, 1] + stats[i, 3] / 2 - middle) <= tall]
    return labels, stats, glyphs


def text_letters(box: np.ndarray) -> tuple[np.ndarray, int]:
    """The box's letters alone (white, letter-sized, on the line), and how many blobs they are: what changes when the
    message does, and only then."""
    labels, stats, glyphs = _glyphs(box)
    letter = np.zeros(len(stats), bool)
    letter[glyphs] = True
    return letter[labels], len(glyphs)


def text_mask(box: np.ndarray) -> np.ndarray:
    return text_letters(box)[0]


_NEAR = np.ones((3, 3), np.uint8)


def text_moved(a: np.ndarray, b: np.ndarray) -> bool:
    """Two letter masks differ by more than the stream's shimmer: pixels of one more than a pixel away from the
    other, over TEXT_STILL of the letters and TEXT_NOISE_PX."""
    near_a = cv2.dilate(a.astype(np.uint8), _NEAR).astype(bool)
    near_b = cv2.dilate(b.astype(np.uint8), _NEAR).astype(bool)
    apart = int(np.count_nonzero(a & ~near_b)) + int(np.count_nonzero(b & ~near_a))
    letters = max(int(np.count_nonzero(a)), int(np.count_nonzero(b)))
    return apart > max(TEXT_NOISE_PX, TEXT_STILL * letters)


def text_crop(box: np.ndarray) -> np.ndarray | None:
    """The message line cut tightly from the box: the recognition model misreads a wide strip of background."""
    _, stats, glyphs = _glyphs(box)
    if len(glyphs) < MIN_LETTERS:
        return None
    tall = float(np.median([stats[i, 3] for i in glyphs]))
    glyphs = [i for i in glyphs if stats[i, 3] >= 0.3 * tall]
    x1, x2 = min(stats[i, 0] for i in glyphs), max(stats[i, 0] + stats[i, 2] for i in glyphs)
    y1, y2 = min(stats[i, 1] for i in glyphs), max(stats[i, 1] + stats[i, 3] for i in glyphs)
    return box[max(0, y1 - PAD_Y) : y2 + PAD_Y, max(0, x1 - PAD_X) : x2 + PAD_X]


def log_open(reference: np.ndarray) -> bool:
    """The battle log panel covers the message box. `is_log_panel` alone (a violet header) also took the dark violet
    arena of runs 20261204-151740/-153645/-162114/-171101/-172904-run for the log, about 1 battle-message frame in 3
    ("Pelipper fainted!", run 20261204-171101-run frame 00080), and those messages were never read. The open log's
    header is lit and its rows are ruled: neither held on any of 615 such battle frames, both on all 618 log
    frames."""
    if not lp.is_log_panel(reference):
        return False
    x1, y1, x2, y2 = PANEL_HEADER
    hsv = cv2.cvtColor(reference[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    hue, (low, high) = hsv[..., 0], VIOLET_HUE
    lit = (hue > low) & (hue < high) & (hsv[..., 1] > VIOLET_SAT) & (hsv[..., 2] >= PANEL_BRIGHT)
    return float(np.mean(lit)) >= PANEL_LIT_SHARE and len(lp.separator_lines(reference)) >= PANEL_SEPARATORS


FORFEIT = re.compile(r"ended due to a forfeit", re.IGNORECASE)


def forfeit_since(reader: MidTurnReader | None, at: float) -> bool:
    """The forfeit message read after `at` (run 20261203-142038-tower: read while the log was open; the peek's
    Fight tap then landed on the ended battle)."""
    return reader is not None and any(FORFEIT.search(m.text) for m in reader.since(at))


OWN_FAINT = re.compile(r"(?!the opposing ).+ fainted!", re.IGNORECASE)
OWN_PIVOT_OUT = re.compile(r"(?!the opposing ).+ went back to.*!", re.IGNORECASE)  # U-turn, Volt Switch, Flip Turn
TRAINER_BEFORE = re.compile(r"^.*?(withdrew |sent out )", re.IGNORECASE)  # "Lwithdrew", "CLI sent out Rotom!"
TRAINER_AFTER = re.compile(r"(went back to).*$", re.IGNORECASE)  # "went back to ZL)!", "went back to pca!"


def message_key(text: str) -> str:
    """A message with the trainer's name taken out: the opponent's name (any script) is read differently from frame
    to frame, so one message came in up to six times (run 20261204-191607-run battle 6: five "withdrew Sableye!",
    each a CG anomaly)."""
    key = TRAINER_BEFORE.sub(r"\1", text.strip())
    return re.sub(r"\s+", "", TRAINER_AFTER.sub(r"\1", key).lower())  # "Dragonitefainted!" is "Dragonite fainted!"


def own_faint_since(reader: MidTurnReader | None, at: float) -> bool:
    """One of ours fainted or left by a pivot move, read after `at`: party rows then are the replacement screen even
    with Back up and the fainted one not in the first row (run 20261204-180742-run frame 00546, a faint; run
    20261204-191607-run battle 2, after U-turn: both read as the party menu and Back tapped)."""
    return reader is not None and any(
        OWN_FAINT.fullmatch(m.text) or OWN_PIVOT_OUT.fullmatch(m.text) for m in reader.since(at)
    )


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
        self.done_at = self.seen_at  # the newest frame looked at, set after the look (`caught_up`)
        self.previous: np.ndarray | None = None  # the last frame's letters
        self.read_mask: np.ndarray | None = None  # the letters at the last read ...
        self.read_count = 0  # ... and their blobs: a last "!" or "." is too few pixels to count as moved

    def start(self) -> None:
        if self.thread is None:
            self.thread = threading.Thread(target=self._loop, name="pcsa-midturn", daemon=True)
            self.thread.start()

    def stop(self) -> None:
        self.stopped.set()

    def since(self, at: float) -> list[Message]:
        with self.lock:
            return [m for m in self.messages if m.at > at]

    def caught_up(self, at: float) -> list[Message]:
        """`since(at)` once the reader has looked at every frame decoded so far, waiting at most CATCH_UP_S: a forced
        replacement is decided the moment its screen is seen, and the message just before it may sit unread in the
        stream (run 20261204-171101-run battle 1 turn 3)."""
        now = self.clock.now()
        for _ in range(round(CATCH_UP_S / CATCH_UP_POLL_S)):
            if self.thread is None or not self.thread.is_alive():
                break
            if not [f for f in self.frames(self.done_at) if f.at <= now]:
                break
            if self.stopped.wait(CATCH_UP_POLL_S):  # the event, not the clock: a test's clock is not moved
                break
        else:
            log.warning("midturn_behind", done_at=round(self.done_at, 3), now=round(now, 3))
        return self.since(at)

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
                    self.done_at = frame.at
            except Exception as error:  # noqa: BLE001 (a reader failure must never stop the turn; it is logged)
                log.warning("midturn_error", error=f"{type(error).__name__}: {error}")
                self.done_at = self.seen_at  # the frame that failed is not looked at again

    def _look(self, box: np.ndarray, at: float, image: np.ndarray) -> None:
        """Read the box when its letters hold still for a frame and differ from the last read's, in pixels or in
        number of blobs: the final "!" (45-68 px) or "." (11-13 px) of a typed line is under the pixel threshold, and
        a line read without it was otherwise never read again (run 20261204-153645-run stills). Text half typed is
        read again as it grows; the whole message then replaces the part of it kept."""
        mask, count = text_letters(box)
        moving = self.previous is None or text_moved(mask, self.previous)
        self.previous = mask
        if moving:
            return
        if self.read_mask is not None and count == self.read_count and not text_moved(mask, self.read_mask):
            return
        self.read_mask, self.read_count = mask, count
        if log_open(to_reference(image, self.viewport)):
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
            last = self.messages[-1].text if self.messages else None
            if last is not None and message_key(last) == message_key(text):
                return  # the same message, its trainer name read differently ("Lwithdrew" / "C withdrew Sableye!")
            if last is not None and text.startswith(last):
                self.messages.pop()  # "Zangoose's Defense and Sp." read while the rest was still being typed
            self.messages.append(Message(at, text, confidence))
        log.event("midturn_message", text=text, confidence=round(confidence, 3))

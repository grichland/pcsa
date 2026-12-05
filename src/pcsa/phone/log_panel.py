"""The in-game battle log panel: pixel checks on a frame and OCR of one settled view. Reference frame."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

import cv2
import numpy as np

from pcsa.phone import log_row_read as rr
from pcsa.phone.log_side import row_side
from pcsa.phone.ocr import REFERENCE, TextReader
from pcsa.phone.sprites import match_log_row

HEADER = (1080, 40, 1260, 105)
HEADER_TALL = (1080, 35, 1260, 120)
CONTENT = (550, 118, 1885, 979)
SEPARATORS = (390, 118, 1880, 979)
SCROLLBAR = (1933, 134, 1941, 959)
LABEL_RIGHT = 880
MESSAGE_LEFT = 900
WHITE_THRESHOLD = rr.WHITE_THRESHOLD
TIMER_BOX = rr.TIMER_BOX
TIMER_OVERLAY_RATIO = 0.9
CLIPPED_ROW_PX = 110  # a full row is 134 px; cut-off edge rows OCR as garbage
FULL_ROW_PX = 133
NO_TEXT = "<no text>"  # a full row where no text was seen: kept as a wildcard for the merge, never read alone


@dataclass
class Row:
    text: str
    bounds: tuple[int, int]
    segments: list[dict]
    sprite: dict | None = None
    side: str | None = None  # own / opp from the category pill colour; None without a pill
    readings: list[dict] = field(default_factory=list)  # every reading of this row in this frame
    covered: bool = False  # under a timer overlay box: readings never count alone


@dataclass
class View:
    source: str
    sha256: str
    turn: int
    scroll: float
    thumb: tuple[int, int]
    at_top: bool
    at_bottom: bool
    has_scrollbar: bool
    rows: list[Row]
    warnings: list[str]
    settled: bool = True  # False: the last capture of a budget-limited climb, never compared with a second one


# Pixel helpers ------------------------------------------------------------------------------------
def crop(frame: np.ndarray, rect: tuple[int, int, int, int]) -> np.ndarray:
    left, top, right, bottom = rect
    return frame[top:bottom, left:right].copy()


def runs(indices: np.ndarray) -> list[tuple[int, int]]:
    if not len(indices):
        return []
    groups = np.split(indices, np.where(np.diff(indices) > 1)[0] + 1)
    return [(int(g[0]), int(g[-1])) for g in groups]


def separator_lines(frame: np.ndarray) -> list[int]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    left, top, right, bottom = SEPARATORS
    contrast = (
        gray[top:bottom, left:right]
        - (gray[top - 3 : bottom - 3, left:right] + gray[top + 3 : bottom + 3, left:right]) / 2
    )
    peaks = np.flatnonzero(np.median(contrast, axis=1) > 20) + top
    return [round((start + end) / 2) for start, end in runs(peaks)]


def same_layout(a: list[int], b: list[int], tolerance: int = 3) -> bool:
    return bool(a) and len(a) == len(b) and all(abs(x - y) <= tolerance for x, y in zip(a, b, strict=True))


def row_bounds(frame: np.ndarray) -> list[tuple[int, int]]:
    lines = separator_lines(frame)
    if not lines:
        raise ValueError("cannot identify battle-log separators")
    edges = [CONTENT[1], *lines, CONTENT[3]]
    return [(a + 5, b - 5) for a, b in zip(edges, edges[1:], strict=False) if b - a > 35]


def scrollbar(frame: np.ndarray, track_top: int = 0) -> tuple[float, tuple[int, int], bool, bool, bool]:
    """(position, thumb, at_top, at_bottom, present). A short log has no scrollbar: top and bottom at once.
    `track_top`: how far below the strip's top the thumb's track starts on this phone (the device profile's
    log_track_top; the moto g play's thumb stops 16 px short of the reference phone's)."""
    strip = crop(frame, SCROLLBAR)
    bright = np.median(np.min(strip, axis=2), axis=1) > 210
    candidates = [(a, b) for a, b in runs(np.flatnonzero(bright)) if b - a >= 10]
    if not candidates:
        return 0.0, (SCROLLBAR[1], SCROLLBAR[3] - 1), True, True, False
    if len(candidates) != 1:
        raise ValueError(f"expected at most one scrollbar thumb; found {len(candidates)}")
    start, end = candidates[0]
    thumb = (start + SCROLLBAR[1], end + SCROLLBAR[1])
    travel = len(strip) - track_top - (end - start + 1)
    if travel <= 0:
        return 0.0, thumb, True, True, False
    offset = start - track_top
    return min(1.0, max(0.0, offset / travel)), thumb, offset <= 5, travel - offset <= 5, True


def text_mask(frame: np.ndarray) -> np.ndarray:
    content = crop(frame, CONTENT)
    small = cv2.resize(content, (content.shape[1] // 4, content.shape[0] // 4), interpolation=cv2.INTER_AREA)
    return np.min(small, axis=2) > WHITE_THRESHOLD


def mask_difference(a: np.ndarray, b: np.ndarray) -> float:
    union = np.count_nonzero(a | b)
    return 0.0 if union == 0 else np.count_nonzero(a ^ b) / union


def timer_overlay_ratio(frame: np.ndarray) -> float:
    """Median brightness inside the MOVE TIME box relative to the panel beside it."""
    v = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[..., 2].astype(np.float32)
    box = v[620:805, 960:1380]
    side = np.concatenate([v[620:805, 600:880].ravel(), v[620:805, 1450:1850].ravel()])
    return float(np.median(box) / max(1.0, float(np.median(side))))


def is_log_panel(frame: np.ndarray) -> bool:
    header = cv2.cvtColor(frame[42:94, 500:1850], cv2.COLOR_BGR2HSV)
    purple = (header[..., 0] > 105) & (header[..., 0] < 145) & (header[..., 1] > 65)
    return bool(np.mean(purple) >= 0.7)


def has_timer_overlay(frame: np.ndarray) -> bool:
    return is_log_panel(frame) and timer_overlay_ratio(frame) < TIMER_OVERLAY_RATIO


def has_overlay(frame: np.ndarray) -> bool:
    """A timer box (MOVE TIME or Until Battle Ends) is shown over the log: the rows under it read as garbage."""
    return is_log_panel(frame) and bool(rr.overlay_boxes(frame))


NOTICE_TOP = 400  # an Android heads-up notification drops from the top of the screen
NOTICE_FILL = 0.35  # share of a pixel row that is light grey: log text never reaches 0.19 (2762 frames)
NOTICE_ROWS = 40  # the "Update complete" pill was 136 rows of it (run 20261203-092229-tower)


def has_notice(frame: np.ndarray) -> bool:
    """An Android notification over the top of the log: a solid light-grey pill, which log text never is."""
    region = frame[:NOTICE_TOP, 300:1850].astype(np.int16)
    low, high = region.min(axis=2), region.max(axis=2)
    filled = ((low > 200) & (high - low < 30)).mean(axis=1) >= NOTICE_FILL
    run = best = 0
    for row in filled:
        run = run + 1 if row else 0
        best = max(best, run)
    return best >= NOTICE_ROWS


def same_viewport(previous: np.ndarray, current: np.ndarray, *, text_tolerance: float = 0.4) -> bool:
    if not is_log_panel(previous) or not is_log_panel(current):
        return False
    if not same_layout(separator_lines(previous), separator_lines(current)):
        return False
    try:
        before, after = scrollbar(previous), scrollbar(current)
    except ValueError:
        return False
    if before[4] != after[4] or any(abs(a - b) > 3 for a, b in zip(before[1], after[1], strict=True)):
        return False
    return mask_difference(text_mask(previous), text_mask(current)) <= text_tolerance


def text_pixels(frame: np.ndarray) -> np.ndarray:
    return rr.text_pixels(frame, rr.overlay_boxes(frame))


# OCR ------------------------------------------------------------------------------------------------
normalize = rr.normalize


def read_turn(frame: np.ndarray, reader: TextReader) -> int | None:
    """The heading's turn; the taller box when the first reads "Turn" alone (the moto g play's heading sits lower:
    run 20261203-031741-tower lost a "1" at the bottom edge)."""
    for box in (HEADER, HEADER_TALL):
        header = crop(frame, box)
        for image in (header, cv2.copyMakeBorder(header, 12, 12, 40, 40, cv2.BORDER_REPLICATE)):
            result = reader.line(image)
            match = re.fullmatch(r"Turn\s*(\d+)", (result[0] if result else "").strip(), re.IGNORECASE)
            if match:
                return int(match[1])
    return _turn_from_white(crop(frame, HEADER_TALL), reader)


DIGIT_LOOKALIKES = str.maketrans("IlL|!OoZzSs", "11111002255")


def _turn_from_white(header: np.ndarray, reader: TextReader) -> int | None:
    """The heading's white text alone, black on white: a thin "1" the plain reads drop comes back, sometimes as
    "I" (run 20261203-042707-tower: "Turn" read alone, "Turn I" from the white pixels)."""
    for threshold in (200, 170):
        mask = (np.min(header, axis=2) > threshold).astype(np.uint8) * 255
        mask = cv2.copyMakeBorder(mask, 20, 20, 60, 60, cv2.BORDER_CONSTANT, value=0)
        result = reader.line(cv2.cvtColor(255 - mask, cv2.COLOR_GRAY2BGR))
        match = re.fullmatch(r"Tu\w{0,2}n\s*([0-9IlL|!OoZzSs]{1,2})", (result[0] if result else "").strip())
        if match:
            return int(match[1].translate(DIGIT_LOOKALIKES))
    return None


def unseen_row(spans: list[tuple[int, int]], index: int, boxes: list) -> list[dict]:
    """A full row between two separators with no text seen in it (text in a colour the mask misses), and not the
    empty page tail below the last row or a row under a timer box: one covered reading, so it stays in the view."""
    top, bottom = spans[index]
    covered = any(b[1] < bottom and b[3] > top for b in boxes)
    if index == len(spans) - 1 or bottom - top < FULL_ROW_PX or covered:
        return []
    reason = "no text seen in the row"
    return [{"text": NO_TEXT, "how": "none", "valid": False, "canonical": None, "wording": None,
             "reason": reason, "covered": True}]  # fmt: skip


def chosen_text(readings: list[dict]) -> str:
    """The frame's own best reading: the first that passes the strict check, else the first as read."""
    valid = [r for r in readings if r["valid"] and not r["covered"]]
    return valid[0]["canonical"] if valid else readings[0]["text"]


def read_view(
    frame: np.ndarray, reader: TextReader, source: str = "<array>", *, sprites: bool = True, track_top: int = 0
) -> View:
    """Read one settled reference-size log frame. Raises ValueError when it is not a readable panel."""
    if (frame.shape[1], frame.shape[0]) != REFERENCE:
        frame = cv2.resize(frame, REFERENCE, interpolation=cv2.INTER_AREA)
    sha = hashlib.sha256(np.ascontiguousarray(frame).tobytes()).hexdigest()
    turn = read_turn(frame, reader)
    if turn is None:
        raise ValueError(f"cannot read the turn header in {source}")
    scroll, thumb, at_top, at_bottom, present = scrollbar(frame, track_top)
    warnings: list[str] = []
    boxes = rr.overlay_boxes(frame)
    pixels = rr.text_pixels(frame, boxes)
    rows = []
    spans = row_bounds(frame)
    for index, (top, bottom) in enumerate(spans):
        cut = bottom - top < FULL_ROW_PX
        edges = (index == 0 and not at_top and cut, index == len(spans) - 1 and not at_bottom and cut)
        areas = ((CONTENT[0], top, LABEL_RIGHT, bottom), (MESSAGE_LEFT, top, CONTENT[2], bottom))
        segments, readings, problems = rr.read_row(frame, pixels, reader, areas, edges, boxes)
        warnings.extend(problems)
        readings = [r for r in readings if r["text"].strip()]  # blank panel under a timer box reads as ""
        if not readings and segments:
            warnings.append(f"row has a category but no message at y={top}:{bottom}")
            continue
        readings = readings or unseen_row(spans, index, boxes)  # warned below: it fails the wording check
        if not readings:
            continue
        text = chosen_text(readings)
        sprite = match_log_row(frame, (top, bottom)) if sprites else None
        row = Row(
            text, (top, bottom), segments, sprite, row_side(frame, (top, bottom)), readings, readings[0]["covered"]
        )
        rows.append(row)
        if any(d["possibly_clipped"] for d in segments):
            warnings.append(f"possibly clipped text at y={top}: {text}")
        if not any(r["valid"] for r in readings):
            warnings.append(
                f"row fails the wording check at {source} box={list(areas[0][:2]) + [CONTENT[2], bottom]}: "
                f"{readings[-1]['reason']}: {readings[0]['text']}"
            )
    if all(r.text == NO_TEXT for r in rows):
        raise ValueError(f"no readable log rows: {source}")
    return View(source, sha, turn, scroll, thumb, at_top, at_bottom, present, rows, warnings)

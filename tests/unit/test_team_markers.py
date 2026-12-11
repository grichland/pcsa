"""Team selection's order badges on the moto g play: the detector boxes none of the italic outlined digits, so each
row's badge crop is read alone (run 20261204-162114-run frame 00026: badges 1/2/3 on Pelipper, Swampert, Greninja)."""

from __future__ import annotations

import numpy as np

from pcsa.common.types import Screen
from pcsa.phone.fields import TEAM_ROW_PITCH, TEAM_ROW_TOP
from pcsa.phone.ocr import TextBox
from pcsa.phone.screens import classify

# The full-frame boxes OCR gave frame 00026 left of x 800 (reference frame): no badge digit among them
FRAME_00026 = [
    ("01:26", (531, 25, 636, 67)), ("pcsa", (516, 108, 574, 142)), ("Pelipper", (343, 165, 452, 216)),
    ("Focus Sash", (394, 216, 509, 250)), ("Azumarill", (347, 294, 460, 334)), ("Sitrus Berry", (390, 337, 516, 384)),
    ("Zangoose", (346, 419, 470, 467)), ("Toxic Orb", (394, 469, 500, 502)), ("Swampert", (345, 546, 468, 590)),
    ("Swampertite", (393, 595, 524, 631)), ("Garchomp", (347, 669, 475, 717)), ("Choice Scarf", (392, 716, 528, 758)),
    ("Greninja", (350, 798, 454, 842)), ("Life Orb", (392, 841, 487, 883)), ("3/3", (403, 928, 456, 967)),
    ("Done", (591, 927, 667, 971)),
]  # fmt: skip
# What the recognizer read from each row's badge crop of that frame (unpicked rows: a letter)
CROP_READS = [("1", 0.907), ("L", 0.414), ("L", 0.578), ("2", 0.946), ("L", 0.457), ("3", 0.892)]


def boxes() -> list[TextBox]:
    return [TextBox(text, 0.99, bounds) for text, bounds in FRAME_00026]


def painted() -> np.ndarray:
    """A frame whose badge crops carry their row number as the pixel value, so the fake reader knows the row."""
    image = np.full((1080, 2340, 3), 200, np.uint8)
    for row in range(6):
        top = TEAM_ROW_TOP + TEAM_ROW_PITCH * row
        image[top + 25 : top + 110, 285:345] = row
    return image


def reader(reads):
    calls = []

    def line(crop: np.ndarray):
        row = int(crop[0, 0, 0])
        calls.append(row)
        return reads[row]

    return line, calls


def test_the_badges_the_detector_misses_are_read_from_their_crops() -> None:
    line, _ = reader(CROP_READS)
    obs = classify(boxes(), painted(), 0.8, line)
    assert obs.screen == Screen.TEAM_SELECT and obs.fields["selected_count"] == 3
    assert obs.fields["markers"] == {0: 1, 3: 2, 5: 3}


def test_a_weak_digit_or_no_reader_is_no_badge() -> None:
    weak = [("2", 0.28) if row == 1 else read for row, read in enumerate(CROP_READS)]  # the wider crop's guess
    line, _ = reader(weak)
    assert classify(boxes(), painted(), 0.8, line).fields["markers"] == {0: 1, 3: 2, 5: 3}
    assert classify(boxes(), painted(), 0.8).fields["markers"] == {}


def test_a_detected_badge_is_not_read_again() -> None:
    line, calls = reader(CROP_READS)
    detected = [*boxes(), TextBox("1", 0.95, (300, 190, 330, 250))]  # the reference phone boxes its badges
    assert classify(detected, painted(), 0.8, line).fields["markers"] == {0: 1, 3: 2, 5: 3}
    assert 0 not in calls

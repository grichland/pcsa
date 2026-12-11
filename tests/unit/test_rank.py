"""The rank card on the rewards and options screens: the italic digit the detector can miss is read beside its label.

Boxes are the OCR of run 20261204-151740-run frame 00282-poll-options (viewport-cropped, reference size), where the
detector found RANK but no box for the 4 beside it.
"""

from __future__ import annotations

import numpy as np

from pcsa.phone.ocr import TextBox
from pcsa.phone.rank import rank_text, read_rank

OPTIONS_BOXES = [
    TextBox("Single Battle", 0.978, (1204, 19, 1373, 71)),
    TextBox("ULTRABALLTIER", 0.996, (1492, 310, 1956, 382)),
    TextBox("RANK", 1.0, (1643, 412, 1743, 454)),
    TextBox("VP Earned", 1.0, (1272, 619, 1424, 663)),
    TextBox("104 VP", 0.998, (1812, 619, 1926, 664)),
]


def marked_frame() -> np.ndarray:
    """A reference frame with the digit's place (00282: x 1750-1801, y 393-450) painted white."""
    image = np.zeros((1080, 2340, 3), np.uint8)
    image[393:450, 1750:1801] = 255
    return image


def test_digit_missed_by_the_detector_is_read_beside_the_label() -> None:
    crops = []

    def line(crop):
        crops.append(crop)
        return "4", 0.998

    rank = read_rank(OPTIONS_BOXES, False, 0.8, marked_frame(), line)
    assert rank is not None and rank["tier"] == "Ultra Ball" and rank["rank"] == 4
    assert len(crops) == 1 and crops[0].max() == 255  # the crop holds the digit's place
    assert rank_text(rank) == "tier=Ultra Ball; rank=4; placement=unknown; rating=unknown"


def test_without_a_line_reader_the_rank_stays_unknown() -> None:
    rank = read_rank(OPTIONS_BOXES, False, 0.8)
    assert rank is not None and rank["tier"] == "Ultra Ball" and rank["rank"] is None


def test_a_doubtful_or_non_digit_line_is_not_a_rank() -> None:
    for answer in (("4", 0.5), ("A", 0.99), ("rank 4", 0.99), None):
        rank = read_rank(OPTIONS_BOXES, False, 0.8, marked_frame(), lambda crop, a=answer: a)
        assert rank is not None and rank["rank"] is None, answer


def test_a_detected_digit_needs_no_line_read() -> None:
    boxes = [*OPTIONS_BOXES, TextBox("4", 1.0, (1755, 399, 1797, 445))]

    def line(crop):
        raise AssertionError("not called when the digit has its own box")

    rank = read_rank(boxes, False, 0.8, marked_frame(), line)
    assert rank is not None and rank["rank"] == 4

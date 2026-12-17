"""A heading the OCR read with a digit too many ("Turn 200" for turn 20)."""

import pytest

from pcsa.live.log_reader import added_digit


@pytest.mark.parametrize(
    ("turn", "last", "want"),
    [(200, 19, 20), (101, 9, 10), (33, 2, 3), (20, 19, 20), (10, 1, 10), (12, 1, 1), (25, 19, 25), (7, None, 7)],
)
def test_added_digit(turn, last, want):
    assert added_digit(turn, last) == want

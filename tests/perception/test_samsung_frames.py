"""The Samsung's frames from run 20261204-222454-run: an open log whose heading OCR missed, yellow "A critical hit!"
rows, and a full log row with no text seen kept for the merge. Screenshots are local-only; cached OCR boxes are not."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from pcsa.common.types import Screen
from pcsa.events.live import convert_rows
from pcsa.events.live_check import problems
from pcsa.events.live_ids import Teams
from pcsa.phone import log_panel as lp
from pcsa.phone import log_row_read as rr
from pcsa.phone.log_merge import BattleLog
from pcsa.phone.log_panel import NO_TEXT, Row, View, read_view
from pcsa.phone.log_vote import text_reading
from pcsa.phone.ocr import TextBox
from pcsa.phone.screens import classify, matching_rules

FRAMES = Path(__file__).resolve().parents[1] / "fixtures" / "samsung"
MIN_CONFIDENCE = 0.8
CRIT = "A critical hit!"
TURN_5 = [  # battle 3, turn 5, as the frames show it
    "Move: Primarina used Sparkling Aria!",
    "HP Lost: Primarina’s HP: 51% → 22%",
    "It’s not very effective...",
    CRIT,
    "Move: The opposing Primarina used Moonblast!",
    "HP Lost: Primarina’s HP: 47 → 0",
    "Fainted: Primarina fainted!",
    "Go! Salamence!",
    "Ability: Salamence’s Intimidate",
    "The opposing Primarina’s Attack fell!",
]
CRIT_ROWS = {  # frame: the crit row's bounds
    "battle-3-visit07-5.jpg": (587, 721),
    "battle-3-visit07-7.jpg": (587, 721),
    "battle-2-visit06-4.jpg": (396, 530),
}


def frame(name: str) -> np.ndarray:
    path = FRAMES / name
    if not path.is_file():
        pytest.skip(f"{name} is a local-only capture (kept out of the repo)")
    image = cv2.imread(str(path))
    assert image is not None
    return image


def cached_boxes(name: str) -> list[TextBox]:
    cache = json.loads((FRAMES / "ocr_cache.json").read_text(encoding="utf-8"))
    return [TextBox(b["text"], b["confidence"], tuple(b["bounds"])) for b in cache[name]]


# The open log with its heading missed ------------------------------------------------------------------------
def test_the_open_log_is_the_log_even_when_its_heading_is_not_read() -> None:
    image = frame("00362-peek-wait.jpg")
    boxes = cached_boxes("00362-peek-wait.jpg")
    assert classify(boxes, image, MIN_CONFIDENCE).fields["turn"] == 6
    headless = [b for b in boxes if not b.norm.startswith("turn")]
    obs = classify(headless, image, MIN_CONFIDENCE)
    assert obs.screen == Screen.LOG and obs.fields["turn"] is None, obs.reason
    assert {screen for _, screen in matching_rules(headless, image, MIN_CONFIDENCE)} == {Screen.LOG}


@pytest.mark.parametrize(
    "name,screen",
    [("00097-switch-party.jpg", Screen.PARTY), ("00096-peek-moves.jpg", Screen.MOVES),
     ("00090-poll-action.jpg", Screen.ACTION)],
)  # fmt: skip
def test_screens_with_battle_info_and_back_are_not_taken_for_the_log(name: str, screen: Screen) -> None:
    obs = classify(cached_boxes(name), frame(name), MIN_CONFIDENCE)
    assert obs.screen == screen, obs.reason


# Yellow row text ----------------------------------------------------------------------------------------------
def message_bands(image: np.ndarray, top: int, bottom: int) -> list:
    mask = rr.text_pixels(image, rr.overlay_boxes(image))
    return rr.bands(mask[top:bottom, lp.MESSAGE_LEFT : lp.CONTENT[2]])


@pytest.mark.parametrize("name", sorted(CRIT_ROWS))
def test_the_yellow_critical_hit_row_has_its_text_band(name: str) -> None:
    assert len(message_bands(frame(name), *CRIT_ROWS[name])) == 1


def synthetic_panel() -> np.ndarray:
    image = np.full((1080, 2340, 3), (150, 40, 90), np.uint8)  # the panel's violet (BGR)
    for y in (296, 440, 584, 728):
        image[y : y + 2, 390:1880] = (230, 160, 190)  # row separators
    return image


def test_yellow_text_counts_in_the_message_column_and_nowhere_else() -> None:
    image = synthetic_panel()
    yellow = (40, 215, 245)
    cv2.putText(image, CRIT, (905, 380), cv2.FONT_HERSHEY_SIMPLEX, 1.3, yellow, 3)
    cv2.putText(image, "30", (1140, 530), cv2.FONT_HERSHEY_SIMPLEX, 2.0, yellow, 6)  # MOVE TIME warning digits
    cv2.circle(image, (470, 650), 40, yellow, -1)  # a gold sprite left of the pills
    assert len(message_bands(image, 301, 435)) == 1
    assert message_bands(image, 445, 579) == []
    mask = rr.text_pixels(image, [])
    assert not mask[589:723, : lp.MESSAGE_LEFT].any()


# A full row with no text seen ---------------------------------------------------------------------------------
class StubReader:
    """The heading reads "Turn 5"; every message band reads as one plain row."""

    min_confidence = MIN_CONFIDENCE

    def read(self, frame: np.ndarray) -> list[TextBox]:
        return []

    def line(self, crop: np.ndarray) -> tuple[str, float] | None:
        return ("Turn 5", 0.99) if crop.shape[1] <= 260 else ("It’s not very effective...", 0.99)


def test_a_full_row_with_no_text_seen_stays_in_the_view_as_a_wildcard() -> None:
    image = synthetic_panel()
    for y in (210, 370, 660):  # rows 0, 1 and 3; row 2 shows nothing; below the last separator the empty tail
        cv2.putText(image, "It's not very effective...", (905, y), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
    view = read_view(image, StubReader(), "synthetic", sprites=False)
    assert [r.text for r in view.rows] == ["It’s not very effective...", "It’s not very effective...", NO_TEXT,
                                           "It’s not very effective..."]  # fmt: skip
    assert view.rows[2].covered and any("no text seen in the row" in w for w in view.warnings)


def test_a_page_with_no_text_seen_anywhere_is_not_a_view() -> None:
    with pytest.raises(ValueError, match="no readable log rows"):
        read_view(synthetic_panel(), StubReader(), "blank", sprites=False)


def view_of(texts: list[str], name: str) -> View:
    rows = []
    for i, text in enumerate(texts):
        bounds = (129 + 144 * i, 263 + 144 * i)
        if text == NO_TEXT:
            reading = lp.unseen_row([bounds, (0, 0)], 0, [])
            rows.append(Row(NO_TEXT, bounds, [], readings=reading, covered=True))
        else:
            rows.append(Row(text, bounds, [], readings=[text_reading(text)]))
    return View(name, name, 5, 0.0, (150, 622), True, False, True, rows, [])


def test_the_merge_takes_the_unseen_rows_text_from_the_frame_that_read_it() -> None:
    unseen = view_of([*TURN_5[:3], NO_TEXT, TURN_5[4]], "visit07-5")
    seen = view_of(TURN_5[:5], "visit07-7")
    report = BattleLog("b").merge([unseen, seen])
    assert report.rows == TURN_5[:5]
    assert not any("no verified overlap" in w for w in report.warnings)


def test_a_row_no_frame_read_goes_to_cg_as_a_valid_unread_event() -> None:
    """A shared change (every phone): the wildcard row that no frame reads stays in the turn and is sent as `unread`
    with its reason, which the LIVE contract accepts."""
    log = BattleLog("b")
    log.merge([view_of([*TURN_5[:3], NO_TEXT, TURN_5[4]], "visit07-5")])
    vote = log.votes[5][3]
    assert (vote["text"], vote["read"]) == (NO_TEXT, "unread")
    teams = Teams(own=("Primarina", "Salamence", "Garchomp"), opp_preview=("Primarina", "Corviknight", "Kingambit"))
    events, _ = convert_rows([{"turn": 5, "index": 3, **vote, "side": None}], teams)
    assert events[-1] == {"k": "unread", "text": NO_TEXT, "category": "no text seen in the row"}
    assert problems(events[-1]) == []


@pytest.mark.ocr
def test_the_panel_reader_reads_the_critical_hit_rows(config) -> None:
    from pcsa.phone.ocr import RapidOcrReader

    reader = RapidOcrReader(config.agent.ocr)
    names = ["battle-3-visit07-5.jpg", "battle-3-visit07-7.jpg", "battle-3-visit07-0.jpg"]
    views = [read_view(frame(n), reader, n, sprites=False, track_top=16) for n in names]
    assert all(CRIT in [r.text for r in v.rows] for v in views[:2])
    report = BattleLog("b").merge(views)
    assert report.rows == TURN_5
    other = read_view(frame("battle-2-visit06-4.jpg"), reader, "battle-2", sprites=False, track_top=16)
    assert CRIT in [r.text for r in other.rows]

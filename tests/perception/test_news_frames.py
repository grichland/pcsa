"""The News page of run 20261207-190452-run: it opened by itself over home after the daily reset, no rule matched it
for 86 frames and eleven sessions gave up on it. Screenshots are local-only; cached OCR boxes are not."""

from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np

from pcsa.common.clock import Deadline, FakeClock
from pcsa.common.config import Config, Viewport
from pcsa.common.types import Observation, Screen
from pcsa.live.fake import ScriptedDevice, ScriptedPerception, Step
from pcsa.live.navigate import Navigator
from pcsa.live.taps import Executor, TapPolicy
from pcsa.phone.ocr import REFERENCE, TextBox
from pcsa.phone.screens import classify, matching_rules, to_reference

FRAMES = Path(__file__).resolve().parents[1] / "fixtures" / "news"
MIN_CONFIDENCE = 0.8
NEWS = "00017-nav-unknown.jpg"  # the page, settled
SLIDING = "00016-nav-home.jpg"  # one frame earlier: home dimmed under the page's footer, then read as home
CLOSE = (893, 976, 982, 1024)  # the Close label as OCR boxed it; Back is at x 1380-1456


def image(name: str) -> np.ndarray:
    """The capture at reference size; a plain frame where the screenshot is not kept (the rules here read text)."""
    read = cv2.imread(str(FRAMES / name)) if (FRAMES / name).is_file() else None
    return np.full((REFERENCE[1], REFERENCE[0], 3), 90, np.uint8) if read is None else to_reference(read)


def cached_boxes(name: str) -> list[TextBox]:
    cache = json.loads((FRAMES / "ocr_cache.json").read_text(encoding="utf-8"))
    return [TextBox(b["text"], b["confidence"], tuple(b["bounds"])) for b in cache[name]]


def observed(name: str) -> Observation:
    return classify(cached_boxes(name), image(name), MIN_CONFIDENCE)


def test_the_news_page_is_a_dialog_closed_by_its_close_button() -> None:
    obs = observed(NEWS)
    assert obs.screen == Screen.DIALOG and obs.reason == "news page"
    assert obs.fields["page"] == "news" and obs.fields["dismiss"]["name"] == "close"
    assert obs.fields["dismiss"]["box"] == CLOSE
    assert matching_rules(cached_boxes(NEWS), image(NEWS), MIN_CONFIDENCE) == [("news page", Screen.DIALOG)]


def test_the_news_page_needs_its_heading_and_both_footer_buttons() -> None:
    boxes = cached_boxes(NEWS)
    heading = [b for b in boxes if not (b.norm == "news" and b.bounds[1] < 100)]
    assert len(heading) == len(boxes) - 1  # the card's own "News" tag further down is not the heading
    for missing in (heading, [b for b in boxes if b.norm != "back"], [b for b in boxes if b.norm != "close"]):
        assert classify(missing, image(NEWS), MIN_CONFIDENCE).reason != "news page"


def test_home_under_the_page_sliding_in_is_not_tapped() -> None:
    """The Battle tile was tapped through the dimmed frame; the page's cards land where the tiles are."""
    boxes = cached_boxes(SLIDING)
    obs = classify(boxes, image(SLIDING), MIN_CONFIDENCE)
    assert obs.screen == Screen.UNKNOWN and "target" not in obs.fields  # waited on; the next frame is the page
    footer = [b for b in boxes if b.norm not in ("close", "back")]
    assert classify(footer, image(SLIDING), MIN_CONFIDENCE).screen == Screen.HOME  # the tiles alone are home


def test_the_navigator_leaves_the_news_page_by_tapping_close(config: Config, fake_clock: FakeClock) -> None:
    obs = observed(NEWS)
    steps = [Step(obs.screen, dict(obs.fields), texts=obs.texts, accept=("@dismiss",)), Step(Screen.LOBBY)]
    device = ScriptedDevice(steps, config.screen, fake_clock)
    perception = ScriptedPerception(device)
    executor = Executor(
        config.screen, Viewport.of_frame(*REFERENCE), config.agent.taps, TapPolicy(config.screen), random.Random(0)
    )
    sent: list[tuple[int, int]] = []
    tap = device.tap
    device.tap = lambda x, y: (sent.append((x, y)), tap(x, y))[1]

    def observe(tag: str):
        frame = device.capture()
        return perception.observe(frame.image, tag), frame

    navigator = Navigator(observe, executor, device, fake_clock, config.agent.navigator, 0.5)
    assert navigator.reach(Screen.LOBBY, Deadline.after(fake_clock, 60)).screen == Screen.LOBBY
    assert device.taps == [(0, "@dismiss")] and device.rejected == []
    (x, y), (left, top, right, bottom) = sent[0], CLOSE
    assert left < x < right and top < y < bottom and len(sent) == 1

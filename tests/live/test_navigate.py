import random

import pytest

from pcsa.common.clock import Deadline, FakeClock
from pcsa.common.config import Config, Viewport
from pcsa.common.errors import Recoverable, SafetyStop
from pcsa.common.types import Screen
from pcsa.live.fake import ScriptedDevice, ScriptedPerception, Step
from pcsa.live.navigate import Navigator
from pcsa.live.taps import BLIND_FORBIDDEN_TEXT, BLIND_TEXT_MARGIN, Executor, TapPolicy
from pcsa.phone.ocr import TextBox
from pcsa.phone.texts import Texts

BOX = {"name": "x", "center": (1400, 300), "box": (1300, 280, 1500, 320)}


def make(config: Config, clock: FakeClock, steps: list[Step]) -> tuple[Navigator, ScriptedDevice]:
    device = ScriptedDevice(steps, config.screen, clock)
    perception = ScriptedPerception(device)
    executor = Executor(
        config.screen, Viewport.of_frame(2340, 1080), config.agent.taps, TapPolicy(config.screen), random.Random(0)
    )

    def observe(tag: str):
        frame = device.capture()
        return perception.observe(frame.image, tag), frame

    return Navigator(observe, executor, device, clock, config.agent.navigator, 0.5), device


def test_title_to_lobby_through_the_menus(config: Config, fake_clock: FakeClock) -> None:
    steps = [
        Step(Screen.TITLE, {"target": BOX}, accept=("@target",)),
        Step(Screen.HOME, {"target": {**BOX, "box": (1330, 300, 1590, 520)}}, accept=("@target",)),
        Step(Screen.BATTLE_MODES, {"target": {**BOX, "box": (1280, 215, 1800, 285)}}, accept=("@target",)),
        Step(Screen.RANKED_FORMATS, {"target": {**BOX, "box": (1250, 455, 1800, 610)}}, accept=("@target",)),
        Step(Screen.TRANSITION, after_s=2.0),
        Step(Screen.LOBBY),
    ]
    navigator, device = make(config, fake_clock, steps)
    obs = navigator.reach(Screen.LOBBY, Deadline.after(fake_clock, 120))
    assert obs.screen == Screen.LOBBY
    assert device.rejected == []


def test_options_and_stray_surfaces(config: Config, fake_clock: FakeClock) -> None:
    steps = [Step(Screen.OPTIONS, accept=("continue_battling",)), Step(Screen.LOBBY)]
    navigator, device = make(config, fake_clock, steps)
    assert navigator.reach(Screen.LOBBY, Deadline.after(fake_clock, 30)).screen == Screen.LOBBY
    steps = [Step(Screen.LOG, accept=("log_back",)), Step(Screen.ACTION)]
    navigator, device = make(config, fake_clock, steps)
    obs = navigator.reach(Screen.LOBBY, Deadline.after(fake_clock, 30))
    assert obs.screen == Screen.LOG  # in-battle surfaces are returned to the caller, never navigated away from
    navigator.back_out(obs)
    assert device.step.screen == Screen.ACTION


def test_the_move_info_view_is_turned_off_before_back(config: Config, fake_clock: FakeClock) -> None:
    steps = [
        Step(Screen.MOVES, {"info_open": True}, accept=("move_info",)),
        Step(Screen.MOVES, {"info_open": False}, accept=("move_back",)),
        Step(Screen.ACTION),
    ]
    navigator, device = make(config, fake_clock, steps)
    navigator.back_out(navigator.observe("t")[0])
    assert device.step.screen == Screen.ACTION and device.rejected == []
    steps = [
        Step(Screen.MOVES, {"info_open": True}, accept=("move_info", "info_close"), advance_on=("info_close",)),
        Step(Screen.MOVES, {"info_open": False}, accept=("move_back",)),
        Step(Screen.ACTION),
    ]
    navigator, device = make(config, fake_clock, steps)
    navigator.back_out(navigator.observe("t")[0])
    assert device.step.screen == Screen.ACTION
    assert [name for _, name in device.taps] == ["move_info", "info_close", "move_back"]


def counting(navigator: Navigator, device: ScriptedDevice) -> dict[str, int]:
    """Counts of the navigator's captures and full observations."""
    counts = {"capture": 0, "observe": 0}
    capture, observe = device.capture, navigator.observe

    def counted_capture():
        counts["capture"] += 1
        return capture()

    def counted_observe(tag: str):
        counts["observe"] += 1
        return observe(tag)

    device.capture = counted_capture  # type: ignore[method-assign]
    navigator.observe = counted_observe
    return counts


def test_a_log_back_that_works_costs_one_capture_and_no_observation(config: Config, fake_clock: FakeClock) -> None:
    navigator, device = make(config, fake_clock, [Step(Screen.LOG, accept=("log_back",)), Step(Screen.ACTION)])
    obs = navigator.observe("t")[0]
    counts = counting(navigator, device)
    assert navigator.back_out(obs) is None
    assert [name for _, name in device.taps] == ["log_back"] and counts == {"capture": 1, "observe": 0}


def test_a_log_back_the_game_ignores_is_tapped_again(config: Config, fake_clock: FakeClock) -> None:
    """Run 20261204-222454-run: the log stayed up through a failed peek and two Back taps."""
    steps = [Step(Screen.LOG, accept=("log_back",)), Step(Screen.LOG, accept=("log_back",)), Step(Screen.ACTION)]
    navigator, device = make(config, fake_clock, steps)
    navigator.back_out(navigator.observe("t")[0])
    assert [name for _, name in device.taps] == ["log_back", "log_back"] and device.step.screen == Screen.ACTION
    navigator, device = make(config, fake_clock, [Step(Screen.LOG, accept=())])
    assert navigator.back_out(navigator.observe("t")[0], look=True) is None  # never closed: bounded, no screen
    assert [name for _, name in device.taps] == ["log_back"] * 3


def test_a_back_out_that_looks_returns_the_screen_it_reached(config: Config, fake_clock: FakeClock) -> None:
    steps = [Step(Screen.MOVES, accept=("move_back",)), Step(Screen.MOVES, accept=("move_back",)),
             Step(Screen.ACTION)]  # fmt: skip
    navigator, device = make(config, fake_clock, steps)
    after = navigator.back_out(navigator.observe("t")[0], look=True)
    assert after is not None and after.screen == Screen.ACTION
    assert [name for _, name in device.taps] == ["move_back", "move_back"]
    navigator, device = make(config, fake_clock, steps)
    counts = counting(navigator, device)
    assert navigator.back_out(navigator.observe("t")[0]) is None  # without a look: one tap, the next poll looks
    assert [name for _, name in device.taps] == ["move_back"] and counts["observe"] == 1


def test_a_failed_capture_after_a_log_back_counts_as_closed(config: Config, fake_clock: FakeClock) -> None:
    """The capture's Transient never escapes to the stray handler or the peek; with a look, the observation decides."""
    steps = [Step(Screen.LOG, accept=("log_back",)), Step(Screen.ACTION, inject="screencap_fail")]
    navigator, device = make(config, fake_clock, steps)
    assert navigator.back_out(navigator.observe("t")[0]) is None and device.failed_captures == 1
    navigator, device = make(config, fake_clock, steps)
    after = navigator.back_out(navigator.observe("t")[0], look=True)
    assert after is not None and after.screen == Screen.ACTION and [n for _, n in device.taps] == ["log_back"]


def test_a_look_that_meets_a_passing_screen_looks_once_more(config: Config, fake_clock: FakeClock) -> None:
    passing = config.agent.navigator.edge_settle_s + 0.2  # still showing at the first look, gone by the second
    steps = [Step(Screen.MOVES, accept=("move_back",)), Step(Screen.TRANSITION, after_s=passing), Step(Screen.ACTION)]
    navigator, device = make(config, fake_clock, steps)
    counts = counting(navigator, device)
    after = navigator.back_out(navigator.observe("t")[0], look=True)
    assert after is not None and after.screen == Screen.ACTION and counts["observe"] == 3


def test_no_retap_past_the_deadline(config: Config, fake_clock: FakeClock) -> None:
    navigator, device = make(config, fake_clock, [Step(Screen.LOG, accept=())])
    navigator.back_out(navigator.observe("t")[0], Deadline.after(fake_clock, 1.0))
    assert [name for _, name in device.taps] == ["log_back"]


def test_unknown_screen_is_dismissed_then_gives_up(config: Config, fake_clock: FakeClock) -> None:
    steps = [Step(Screen.UNKNOWN, {"dismiss": BOX}, accept=("@dismiss",)), Step(Screen.LOBBY)]
    navigator, device = make(config, fake_clock, steps)
    assert navigator.reach(Screen.LOBBY, Deadline.after(fake_clock, 120)).screen == Screen.LOBBY
    steps = [Step(Screen.UNKNOWN, {}, accept=())]
    navigator, device = make(config, fake_clock, steps)
    with pytest.raises(Recoverable, match="unknown screen"):
        navigator.reach(Screen.LOBBY, Deadline.after(fake_clock, 600))


def test_a_screen_that_never_changes_is_recoverable(config: Config, fake_clock: FakeClock) -> None:
    steps = [Step(Screen.OPTIONS, accept=())]
    navigator, device = make(config, fake_clock, steps)
    with pytest.raises(Recoverable, match="did not change"):
        navigator.reach(Screen.LOBBY, Deadline.after(fake_clock, 600))
    assert all(name == "continue_battling" for _, name in device.taps)


def test_the_centre_tap_is_allowed_only_on_disconnect_screens_and_never_near_forbidden_words(config: Config) -> None:
    policy = TapPolicy(config.screen)
    centre = config.screen.resolve("screen_centre", Viewport.of_frame(2340, 1080))
    cx, cy = centre.center
    for screen in (Screen.UNKNOWN, Screen.COMM_ERROR, Screen.DIALOG, Screen.TRANSITION):
        policy.check(screen, "screen_centre", cx, cy, Texts([]))
    for screen in (Screen.ACTION, Screen.MOVES, Screen.PARTY, Screen.LOBBY, Screen.OPTIONS, Screen.RANKED_FORMATS):
        with pytest.raises(SafetyStop):
            policy.check(screen, "screen_centre", cx, cy)
    for corner in ((centre.x1, centre.y1), (centre.x2, centre.y2)):
        assert policy.blocked("screen_centre", *corner, None) is None
    for word in ("Forfeit", "Quit Battling", "Edit Team", "Rating", "Shop", "Double Battle"):
        texts = Texts([TextBox(word, 0.6, (cx + 30, cy + 30, cx + 200, cy + 70))], 0.5)
        assert policy.blocked("screen_centre", cx, cy, texts, BLIND_FORBIDDEN_TEXT, BLIND_TEXT_MARGIN) is not None

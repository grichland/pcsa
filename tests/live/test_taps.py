import random

import pytest

from pcsa.common.clock import FakeClock
from pcsa.common.config import Config, Viewport
from pcsa.common.errors import SafetyStop
from pcsa.common.types import Screen
from pcsa.live.device import Transport
from pcsa.live.taps import Executor, TapPolicy
from pcsa.phone.ocr import TextBox
from pcsa.phone.texts import Texts


class RecordingDevice:
    serial = "X"

    def __init__(self) -> None:
        self.taps: list[tuple[int, int]] = []

    def tap(self, x, y):
        self.taps.append((x, y))
        return Transport("tap", (x, y), 0.01)


@pytest.fixture
def executor(config: Config) -> Executor:
    return Executor(
        config.screen, Viewport.of_frame(2340, 1080), config.agent.taps, TapPolicy(config.screen), random.Random(1)
    )


def test_plans_land_inside_their_regions(executor: Executor, config: Config) -> None:
    plan = executor.plan_move(2, mega=True, focused_row=None)
    assert [t.name for t in plan] == ["fight", "mega", "move_rows2", "move_rows2_confirm"]
    for tap in plan:
        name = tap.name.removesuffix("_confirm").rstrip("0123456789")
        index = 2 if name == "move_rows" else None
        assert config.screen.resolve(name, Viewport.of_frame(2340, 1080), index).contains(tap.rx, tap.ry)


def test_focused_row_needs_one_tap(executor: Executor) -> None:
    assert [t.name for t in executor.plan_move(1, False, focused_row=1)] == ["fight", "move_rows1"]
    assert [t.name for t in executor.plan_switch(2)] == ["pokemon", "party_rows2", "party_rows2_open", "switch_in"]
    assert [t.name for t in executor.plan_forced(1, focused_row=1)] == ["party_rows1", "switch_in"]
    assert [t.name for t in executor.plan_team([2, 0, 1])] == ["team_rows2", "team_rows0", "team_rows1", "team_done"]


def test_switch_target_bounds(executor: Executor) -> None:
    with pytest.raises(ValueError):
        executor.plan_switch(0)
    assert executor.plan_switch(1)[1].name == "party_rows1"


def test_points_scale_through_the_viewport(config: Config) -> None:
    letterboxed = Executor(
        config.screen, Viewport(x=160, y=0, w=1600, h=738), config.agent.taps, TapPolicy(config.screen)
    )
    tap = letterboxed.point("fight")
    assert 160 + 0.87 * 1600 < tap.x < 160 + 0.92 * 1600
    assert 0.59 * 738 < tap.y < 0.69 * 738


def test_policy_refuses_taps_outside_the_screen_whitelist(executor: Executor, fake_clock: FakeClock) -> None:
    device = RecordingDevice()
    with pytest.raises(SafetyStop, match="not allowed"):
        executor.execute(executor.plan_move(0, False, None), Screen.LOBBY, device, fake_clock, 0.5)
    assert device.taps == []


def test_policy_refuses_forbidden_geometry_and_text(executor: Executor) -> None:
    policy = executor.policy
    with pytest.raises(SafetyStop, match="forbidden area"):
        policy.check(Screen.LOBBY, "team_details_back", 302, 77)
    texts = Texts([TextBox("Forfeit", 0.95, (1500, 900, 1800, 960))])
    with pytest.raises(SafetyStop, match="Forfeit"):
        policy.check(Screen.LOBBY, "begin_matchmaking", 1600, 930, texts)
    policy.check(
        Screen.LOBBY,
        "begin_matchmaking",
        1600,
        930,
        Texts([TextBox("Begin Matchmaking", 0.95, (1500, 900, 1800, 960))]),
    )


def test_execute_sends_taps_with_spacing(executor: Executor, fake_clock: FakeClock) -> None:
    device = RecordingDevice()
    result = executor.execute(executor.plan_move(0, False, None), Screen.ACTION, device, fake_clock, 0.5)
    assert len(device.taps) == 3 and result.error is None
    assert fake_clock.sleeps == [0.5, 0.5]
    assert result.first_tap_at is not None and result.last_tap_at is not None


def test_the_exit_icon_circle_holds_in_battle_but_not_on_the_menus_back_arrow(config: Config) -> None:
    """moto g play: the menus' Back arrow (reference 240, 29) sits inside the battle exit icon's circle."""
    from pcsa.common.config import Circle

    screen = config.screen.model_copy(update={"forbidden": [Circle(x=0.0968, y=0.0556, r=0.03, battle_only=True)]})
    policy = TapPolicy(screen)
    policy.check(Screen.TEAM_DETAILS, "team_details_back", 240, 29)  # a menu: allowed
    with pytest.raises(SafetyStop):
        policy.check(Screen.ACTION, "view_log", 240, 29)  # a battle screen: refused
    assert policy.blocked("centre", 240, 29, None) is not None  # the blind taps keep the circle everywhere


def test_blind_taps_refuse_android_sheets(config: Config) -> None:
    from pcsa.live.taps import BLIND_FORBIDDEN_TEXT

    policy = TapPolicy(config.screen)
    texts = Texts([TextBox("File Transfer", 0.95, (1100, 540, 1400, 600))])
    assert policy.blocked("centre", 1217, 582, texts, BLIND_FORBIDDEN_TEXT, 200) is not None


def test_mega_is_tapped_where_the_move_list_showed_it(executor: Executor) -> None:
    """The moto g play's battle controls sit further right than the reference phone's: the label read on the move
    list is tapped, the configured spot only when none was read."""
    box = (1407.0, 971.0, 1626.0, 1011.0)  # the label read on run 20261203-021813-tower's move list
    taps = executor.plan_move(1, True, None, {"name": "mega", "center": (1516, 991), "box": box})
    mega = [t for t in taps if t.name == "mega"]
    assert len(mega) == 1 and box[0] < mega[0].rx < box[2] and 850 <= mega[0].ry <= 932  # the icon above the label
    fallback = [t for t in executor.plan_move(1, True, None) if t.name == "mega"]
    region = executor.rect("mega")
    assert len(fallback) == 1 and region.x1 <= fallback[0].rx <= region.x2
    assert [t.name for t in executor.plan_move(1, False, None, {"box": box})].count("mega") == 0


def test_every_executed_plan_is_one_taps_event(
    executor: Executor, fake_clock: FakeClock, config: Config, monkeypatch
):
    """Run 20261207-211628-run battle 1: a switch and a move were played that no record of pcsa's taps could
    confirm or rule out, because the taps' coordinates were never written."""
    from pcsa.common import log

    seen: list[tuple[str, dict]] = []
    monkeypatch.setattr(log, "event", lambda name, **data: seen.append((name, data)))
    device = RecordingDevice()
    executor.execute(executor.plan_move(2, False, None), Screen.ACTION, device, fake_clock, 0.5)
    assert [name for name, _ in seen] == ["taps"] and seen[0][1]["screen"] == "action"
    taps = seen[0][1]["taps"]
    assert [t["name"] for t in taps] == ["fight", "move_rows2", "move_rows2_confirm"]
    reference = Viewport.of_frame(2340, 1080)
    for tap, (name, index) in zip(taps, (("fight", None), ("move_rows", 2), ("move_rows", 2)), strict=True):
        assert config.screen.resolve(name, reference, index).contains(tap["rx"], tap["ry"])
        assert (tap["x"], tap["y"]) == executor.to_device(tap["rx"], tap["ry"]) and tap["ok"] is True
    assert [t["at"] for t in taps] == [1000.0, 1000.5, 1001.0] and all(t["transport_s"] == 0.01 for t in taps)
    assert [t["ago_s"] for t in taps] == [1.0, 0.5, 0.0]
    assert [(t["x"], t["y"]) for t in taps] == device.taps


def test_a_plan_whose_tap_fails_is_on_record_too(executor: Executor, fake_clock: FakeClock, monkeypatch) -> None:
    from pcsa.common import log

    seen: list[tuple[str, dict]] = []
    monkeypatch.setattr(log, "event", lambda name, **data: seen.append((name, data)))
    monkeypatch.setattr(log, "warning", lambda name, **data: None)

    class Failing(RecordingDevice):
        def tap(self, x, y):
            if self.taps:
                raise OSError("adb gone")
            return super().tap(x, y)

    result = executor.execute(executor.plan_move(0, False, None), Screen.ACTION, Failing(), fake_clock, 0.5)
    assert result.error is not None and [t["ok"] for t in seen[0][1]["taps"]] == [True, False]
    assert executor.execute([], Screen.ACTION, Failing(), fake_clock, 0.5).taps == [] and len(seen) == 1

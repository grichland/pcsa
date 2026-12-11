"""When a battle screen nobody knows counts as a disconnect (and gets tapped)."""

from __future__ import annotations

from types import SimpleNamespace

from pcsa.common.clock import FakeClock
from pcsa.common.types import Observation, Screen
from pcsa.live import reconnect
from tests import configs

NAVIGATOR = configs.section("navigator")


def session(clock: FakeClock, since: float) -> SimpleNamespace:
    return SimpleNamespace(
        battle=SimpleNamespace(finished=False),
        clock=clock,
        screen_since=since,
        agent=SimpleNamespace(navigator=NAVIGATOR),
    )


def test_an_unknown_frame_mid_battle_is_waited_out_before_any_tap() -> None:
    """Run 20261203-045833-tower: an item banner over the battle read as unknown and the centre was tapped at once."""
    clock = FakeClock(start=100.0)
    unknown = Observation(Screen.UNKNOWN, (2340, 1080))
    assert not reconnect.applies(session(clock, 100.0), unknown)
    clock.advance(NAVIGATOR.unknown_grace_s)
    assert reconnect.applies(session(clock, 100.0), unknown)


def test_an_error_dialog_counts_at_once() -> None:
    clock = FakeClock(start=100.0)
    assert reconnect.applies(session(clock, 100.0), Observation(Screen.COMM_ERROR, (2340, 1080)))

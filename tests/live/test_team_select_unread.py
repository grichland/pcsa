"""Team selection is not decided on a frame where none of our names reads and no sheet is held; Done waits for the
picks to settle."""

from __future__ import annotations

from types import SimpleNamespace

from pcsa.common.clock import FakeClock
from pcsa.common.types import Observation, Screen
from pcsa.live.taps import Tap
from pcsa.live.team_read import ROSTER_WAIT_UNTIL_S, roster_unread, tap_lineup


def obs(roster, timer: str | None) -> Observation:
    return Observation(Screen.TEAM_SELECT, (2340, 1080), fields={"roster": roster, "timer": timer})


def session(team=None, previous: Screen | None = None) -> SimpleNamespace:
    return SimpleNamespace(team=team, previous=Observation(previous, (2340, 1080)) if previous else None)


def test_a_dimmed_frame_waits_while_the_timer_allows() -> None:
    """Run 20261202-210150-tower: Android dimmed the game as its update dialog came up; all six names unread."""
    blind = (None,) * 6
    assert roster_unread(session(), obs(blind, "01:30"), 90)
    assert not roster_unread(session(), obs(blind, "01:00"), ROSTER_WAIT_UNTIL_S)  # time to choose anyway
    assert roster_unread(session(), obs(blind, None), None)  # no timer read: one more frame
    assert not roster_unread(session(previous=Screen.TEAM_SELECT), obs(blind, None), None)


def test_a_readable_roster_or_a_held_sheet_never_waits() -> None:
    assert not roster_unread(session(), obs(("Charizard",) + (None,) * 5, "01:30"), 90)
    assert not roster_unread(session(team=object()), obs((None,) * 6, "01:30"), 90)


def tapping_session() -> SimpleNamespace:
    clock = FakeClock()
    sent: list[tuple[float, list[str], Screen]] = []
    timing = SimpleNamespace(team_done_settle_s=1.5)
    return SimpleNamespace(
        clock=clock,
        sent=sent,
        agent=SimpleNamespace(timing=timing),
        execute=lambda plan, screen, obs: sent.append((clock.now(), [t.name for t in plan], screen)),
    )


def test_done_waits_for_the_picks_to_settle() -> None:
    """Runs 20261204-151740-run and 20261204-153645-run: a Done 0.5 s after the third pick was ignored every battle."""
    s = tapping_session()
    plan = [Tap(name, 0, 0) for name in ("team_rows2", "team_rows0", "team_rows3", "team_done")]
    tap_lineup(s, obs(("Pelipper",), "01:29"), plan)
    assert [(at, names) for at, names, _ in s.sent] == [
        (0.0, ["team_rows2", "team_rows0", "team_rows3"]),
        (1.5, ["team_done"]),
    ]
    assert {screen for _, _, screen in s.sent} == {Screen.TEAM_SELECT}


def test_a_done_alone_is_tapped_at_once() -> None:
    s = tapping_session()
    tap_lineup(s, obs(("Pelipper",), "01:26"), [Tap("team_done", 0, 0)])
    assert [(at, names) for at, names, _ in s.sent] == [(0.0, ["team_done"])] and s.clock.sleeps == []

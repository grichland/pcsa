"""Team selection is not decided on a frame where none of our names reads and no sheet is held."""

from __future__ import annotations

from types import SimpleNamespace

from pcsa.common.types import Observation, Screen
from pcsa.live.team_read import ROSTER_WAIT_UNTIL_S, roster_unread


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

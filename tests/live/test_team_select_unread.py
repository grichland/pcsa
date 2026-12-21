"""Team selection is not decided on a frame where none of our names reads and no sheet is held; after Done the next
screen check waits for the game to leave team selection, and a lineup is re-tapped only from whole badges."""

from __future__ import annotations

from types import SimpleNamespace

from pcsa.common.clock import FakeClock
from pcsa.common.types import Observation, Screen
from pcsa.live.handlers import repair_team_selection
from pcsa.live.taps import Tap
from pcsa.live.team_read import roster_unread, tap_lineup
from pcsa.phone.log_merge import BattleLog
from pcsa.run.battle_state import BattleRecord
from tests import configs

WAIT_UNTIL_S = configs.section("timing").roster_wait_until_s


def obs(roster, timer: str | None) -> Observation:
    return Observation(Screen.TEAM_SELECT, (2340, 1080), fields={"roster": roster, "timer": timer})


def session(team=None, previous: Screen | None = None) -> SimpleNamespace:
    return SimpleNamespace(team=team, previous=Observation(previous, (2340, 1080)) if previous else None)


def test_a_dimmed_frame_waits_while_the_timer_allows() -> None:
    """Android dimmed the game as its update dialog came up; all six names unread."""
    blind = (None,) * 6
    assert roster_unread(session(), obs(blind, "01:30"), 90, WAIT_UNTIL_S)
    assert not roster_unread(session(), obs(blind, "01:00"), WAIT_UNTIL_S, WAIT_UNTIL_S)  # time to choose anyway
    assert roster_unread(session(), obs(blind, None), None, WAIT_UNTIL_S)  # no timer read: one more frame
    assert not roster_unread(session(previous=Screen.TEAM_SELECT), obs(blind, None), None, WAIT_UNTIL_S)


def test_a_readable_roster_or_a_held_sheet_never_waits() -> None:
    assert not roster_unread(session(), obs(("Charizard",) * 6, "01:30"), 90, WAIT_UNTIL_S)
    # one name unread with no sheet held: an earlier run's sheet could not be taken, so wait for a better frame
    assert roster_unread(session(), obs(("Charizard",) * 5 + (None,), "01:30"), 90, WAIT_UNTIL_S)
    assert not roster_unread(session(team=object()), obs((None,) * 6, "01:30"), 90, WAIT_UNTIL_S)


def tapping_session() -> SimpleNamespace:
    clock = FakeClock()
    sent: list[tuple[float, list[str], Screen]] = []
    timing = SimpleNamespace(team_done_wait_s=1.5)
    executor = SimpleNamespace(
        plan_team=lambda rows: [Tap(f"team_rows{i}", 0, 0) for i in rows] + [Tap("team_done", 0, 0)]
    )
    return SimpleNamespace(
        clock=clock,
        sent=sent,
        agent=SimpleNamespace(timing=timing, navigator=configs.section("navigator")),
        phone=SimpleNamespace(executor=executor),
        pause=lambda: sent.append((clock.now(), ["pause"], Screen.TEAM_SELECT)),
        execute=lambda plan, screen, obs: sent.append((clock.now(), [t.name for t in plan], screen)),
    )


def test_the_next_check_waits_after_done() -> None:
    """The frame taken at once after Done still showed 3/3, and the "repair" Done after it was followed within 0.7 s
    by the prep screen: the first Done had gone through."""
    s = tapping_session()
    plan = [Tap(name, 0, 0) for name in ("team_rows2", "team_rows0", "team_rows3", "team_done")]
    tap_lineup(s, obs(("Pelipper",), "01:29"), plan)
    assert [(at, names) for at, names, _ in s.sent] == [
        (0.0, ["team_rows2", "team_rows0", "team_rows3", "team_done"])
    ]
    assert {screen for _, _, screen in s.sent} == {Screen.TEAM_SELECT} and s.clock.sleeps == [1.5]


def team_obs(markers: dict, count: int) -> Observation:
    return Observation(Screen.TEAM_SELECT, (2340, 1080), fields={"markers": markers, "selected_count": count})


def battle() -> BattleRecord:
    return BattleRecord(1, "b-1", ("Pelipper",) * 6, BattleLog("b-1"), requested=[0, 3, 5])


def test_a_full_lineup_with_its_badges_read_gets_done_only() -> None:
    s = tapping_session()
    repair_team_selection(s, team_obs({0: 1, 3: 2, 5: 3}, 3), battle())
    assert [names for _, names, _ in s.sent] == [["team_done"]]


def test_a_misread_badge_never_re_taps_a_row() -> None:
    """Two badges read as 1 (or one missing): re-tapping rows from them could deselect a pick; Done alone."""
    for markers in ({0: 1, 3: 1, 5: 3}, {0: 1, 5: 3}):
        s = tapping_session()
        repair_team_selection(s, team_obs(markers, 3), battle())
        assert [names for _, names, _ in s.sent] == [["team_done"]]
    s = tapping_session()
    repair_team_selection(s, team_obs({0: 2}, 2), battle())  # an unfinished lineup misread: look again
    assert [names for _, names, _ in s.sent] == [["pause"]]


def test_an_unfinished_lineup_is_completed_from_whole_badges() -> None:
    s = tapping_session()
    repair_team_selection(s, team_obs({0: 1, 3: 2}, 2), battle())
    assert [names for _, names, _ in s.sent] == [["team_rows5", "team_done"]]

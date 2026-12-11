"""The team brought when the game chose the lineup (the selection timed out): slots 1-3, lead first."""

from __future__ import annotations

from pcsa.live.team_check import check_team
from pcsa.phone.log_merge import BattleLog
from pcsa.run.battle_state import BattleRecord
from tests.live.turn_rig import TEAM


def battle(requested, auto: bool) -> BattleRecord:
    return BattleRecord(1, "b-1", TEAM.names, BattleLog("b-1"), requested=list(requested), team_submitted=True,
                        team_auto=auto)  # fmt: skip


def test_an_automatic_lineup_is_taken_even_when_the_lead_fits_the_request() -> None:
    b = battle([0, 4, 5], auto=True)  # the lead the game sent, Gholdengo, was also requested
    assert check_team(b, active="Gholdengo") and b.requested == [0, 1, 2]
    assert b.requested_at_preview == [0, 4, 5] and not check_team(b, active="Gholdengo")


def test_an_automatic_lineup_that_the_battle_contradicts() -> None:
    b = battle([4, 5, 3], auto=True)
    assert check_team(b, active="Gholdengo") and b.requested == [0, 1, 2]


def test_without_the_notice_a_fitting_lead_changes_nothing() -> None:
    b = battle([0, 4, 5], auto=False)
    assert not check_team(b, active="Gholdengo") and b.requested == [0, 4, 5]


def test_a_sheet_from_an_earlier_run_is_taken_only_when_names_and_items_match(tmp_path) -> None:
    import json

    from pcsa.live.team_read import previous_team
    from tests.live.turn_rig import TEAM

    run = tmp_path / "20261202-170154-tower"
    run.mkdir()
    (run / "own_team.json").write_text(json.dumps({"team": TEAM.record()}), encoding="utf-8")
    names = TEAM.names
    items = tuple(m.item or "" for m in TEAM.members)
    found = previous_team(tmp_path, names, items)
    assert found is not None and found[0].names == names
    assert previous_team(tmp_path, names, ("Leftovers", *items[1:])) is None or items[0] == "Leftovers"
    assert previous_team(tmp_path, names[:5], items[:5]) is None


def test_an_unread_move_is_filled_from_an_earlier_complete_read(tmp_path) -> None:
    import dataclasses
    import json

    from pcsa.battle.teams import Team
    from pcsa.live.team_read import fill_from_previous
    from tests.live.turn_rig import TEAM

    run = tmp_path / "20261202-190854-tower"
    run.mkdir()
    (run / "own_team.json").write_text(json.dumps({"team": TEAM.record()}), encoding="utf-8")
    first = TEAM.members[0]
    gap = dataclasses.replace(first, moves=(None, *first.moves[1:]))
    filled = fill_from_previous(Team(TEAM.name, (gap, *TEAM.members[1:])), tmp_path)
    assert filled.members[0].moves == first.moves
    wrong = dataclasses.replace(first, moves=(None, "Splash", *first.moves[2:]))  # a move the earlier sheet lacks
    assert fill_from_previous(Team(TEAM.name, (wrong, *TEAM.members[1:])), tmp_path).members[0].moves[0] is None


def test_an_incomplete_earlier_read_is_never_taken(tmp_path) -> None:
    import dataclasses
    import json

    from pcsa.battle.teams import Team
    from pcsa.live.team_read import previous_team
    from tests.live.turn_rig import TEAM

    first = TEAM.members[0]
    gap = Team(TEAM.name, (dataclasses.replace(first, moves=(None, *first.moves[1:])), *TEAM.members[1:]))
    run = tmp_path / "20261202-200710-tower"
    run.mkdir()
    (run / "own_team.json").write_text(json.dumps({"team": gap.record()}), encoding="utf-8")
    assert previous_team(tmp_path, TEAM.names, tuple(m.item or "" for m in TEAM.members)) is None

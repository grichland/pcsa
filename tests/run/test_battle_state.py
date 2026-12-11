"""Name matching in battle_state; the page's decision schema."""

from __future__ import annotations

from pcsa.run import recorder, watch_battle
from pcsa.run.battle_state import same_name_in


def test_a_curly_apostrophe_keeps_a_name_in_one_word() -> None:
    # Split at the apostrophe, neither half is close enough to the whole name.
    assert same_name_in("Go! Abcd’efgh!", "Abcd’efgh")
    assert same_name_in("Go! Abcd'efgh!", "Abcd'efgh")
    assert not same_name_in("Go! Abcd efgh!", "Abcd’efgh")


def test_the_page_reads_the_schema_the_recorder_writes() -> None:
    assert watch_battle.SCHEMA == recorder.DECISION_SCHEMA

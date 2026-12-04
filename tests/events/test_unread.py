"""`unread` events carry the log's own label and the side only when the row is sure of them. The reader-flagged rows
are real: run, battle and row as recorded in that battle's log.jsonl."""

from __future__ import annotations

import pytest
from tests.live.turn_rig import PREVIEW, TEAM

from pcsa.battle.log_rows import RawRow, split_category
from pcsa.events.live import Converter, convert_rows
from pcsa.events.live_check import problems
from pcsa.events.live_ids import Teams
from pcsa.events.unread import unread
from pcsa.live.battle_events import BattleEvents
from pcsa.phone.log_merge import BattleLog
from pcsa.run.battle_state import BattleRecord

TEAMS = Teams(own=("Mamoswine", "Garchomp", "Golisopod"), opp_preview=("Glimmora", "Lucario", "Garchomp"))

# (text, reason, pill side as recorded) -> the fields beyond k, text and category
RECORDED = [
    # 20261123-131247-run battle-1 T3#2: a garbled HP row, its label read
    (("HP Lost: Toxapex’s HP: 84% → 4701", "no known wording", "opp"), {"label": "HP Lost", "side": "opp"}),
    # 20261120-045331-run battle-29 T1#3
    (("HP Lost: Cin lerace’s HP: 15; → ]43 -", "no known wording", "own"), {"label": "HP Lost", "side": "own"}),
    # 20261129-123009-run battle-3 T1#3: their send-out, the name not read
    (("D.C sent out Drag .", "not a legal name: MON='Drag'", None), {"side": "opp"}),
    # 20261124-205207-run battle-1 T1#0
    (("sent out Metagross the 100x Victorious!", "not a legal name: MON='s the 100x Victorious'", None),
     {"side": "opp"}),
    # 20261123-211150-run battle-5 T5#1: our send-out, the title taken for the name
    (("Go! Blaziken the Early Riser!", "not a legal name: MON='Blaziken the Early Riser'", None), {"side": "own"}),
    # 20261119-202353-run battle-1 T3#3: no label, no sure side (a bare name is no sign)
    (("Gh Idengo’s Air Balloon Dopped!", "no known wording", None), {}),
    # 20261201-151759-run battle-9 T2#0: a send-out too garbled to say whose
    (("• Gu! Ciluerdce!", "no known wording", None), {}),
    # 20261123-131247-run battle-1 T3#4: read through the MOVE TIME overlay
    (("Move: The opposing Toxapex used Toxic!", "read only through a timer overlay", "opp"),
     {"label": "Move", "side": "opp"}),
    # 20261125-011844-run battle-5 T11#7: through the overlay, no label
    (("It’s super effective!", "read only through a timer overlay", None), {}),
    # 20261126-011626-run battle-6 T11#3: wording and pill agree
    (("Fainted: The opposing Chariz . inted!", "no known wording", "opp"), {"label": "Fainted", "side": "opp"}),
    # 20261201-151759-run battle-9 T2#2: the pill alone gives the side
    (("Mega Evolution: The eg Chaiar!", "no known wording", "opp"), {"label": "Mega Evolution", "side": "opp"}),
    # 20261120-045331-run battle-30 T6#4: the frames saw two different rows, the pill colour unclear
    (("HP Lost: Golisopod’s HP: 95 → 0",
      "frames disagree: HP Lost: Golisopod’s HP: 95 → 0 | Move: The opposing Primarina used Sparkling Aria!",
      "unknown"), {}),
    # 20261124-155552-run battle-1 T3#1: the readings disagree on the label, the pill does not
    (("HP Lost: Hippowdon’s HP: 66% → 0%", "frames disagree: HP Lost: Hippowdon’s HP: 66% → 0% | It’s super effective!",
      "opp"), {"side": "opp"}),
    # 20261128-002144-run battle-51 T1#9
    (("HP Lost: Salamence’s HP: 100% → 76%", "read only through a timer overlay", "opp"),
     {"label": "HP Lost", "side": "opp"}),
]


@pytest.mark.parametrize(("row", "fields"), RECORDED)
def test_recorded_unread_rows(row: tuple, fields: dict) -> None:
    text, reason, side = row
    events, _ = convert_rows([{"turn": 1, "index": 0, "text": text, "read": "unread", "reason": reason,
                               "side": side}], TEAMS)  # fmt: skip
    assert events[1] == {"k": "unread", "text": text, "category": reason, **fields}
    assert problems(events[1]) == []


def test_a_pill_the_wording_contradicts_gives_no_side() -> None:
    assert "side" not in unread("Move: The opposing Toxapex used Toxic!", "no known wording", "own")
    assert unread("Go! Zzqqx!", "no known wording", "opp") == {"k": "unread", "text": "Go! Zzqqx!",
                                                               "category": "no known wording"}


def test_a_label_is_one_of_the_games_own() -> None:
    assert "label" not in unread("Ivove: Mamoswine used Ice Shard!")  # "Move" misread
    assert "label" not in unread("Until Battle Ends")
    assert unread("Move +1 Priority: Mamoswine used Ice Shrd!")["label"] == "Move"  # the badge is not the label
    assert unread("Ability Changed: X: OLD → NEW")["label"] == "Ability Changed"


def row(text: str) -> RawRow:
    category, message = split_category(text)
    return RawRow("T1#0", 1, 0, text, category, message)


@pytest.mark.parametrize(
    ("text", "pill", "fields"),
    [
        ("Go! Zzqqx!", None, {"side": "own"}),  # no legal name: the converter sends it as unread
        ("Oleana sent out Zzqqx!", None, {"side": "opp"}),
        ("Move: Mamoswine used Zzqqx Blast!", "own", {"category": "Move", "label": "Move", "side": "own"}),
        ("Move: Mamoswine used Zzqqx Blast!", None, {"category": "Move", "label": "Move"}),
        ("Held Item: Glimmora’s Qwzxv Thing", "opp", {"category": "Held Item", "label": "Held Item", "side": "opp"}),
        ("Until Battle Ends", None, {}),
    ],
)
def test_rows_the_converter_cannot_map(text: str, pill: str | None, fields: dict) -> None:
    event = Converter(TEAMS).row(row(text), pill)
    assert event == {"k": "unread", "text": text, **fields}
    assert problems(event) == []


def test_mapped_rows_are_unchanged() -> None:
    convert = Converter(TEAMS)
    assert convert.row(row("Move: The opposing Glimmora used Stealth Rock!"), "opp") == {
        "k": "move", "side": "opp", "mon": "glimmora", "move": "stealthrock"}
    assert convert.row(row("U- sent out Glimmora!")) == {"k": "enter", "side": "opp", "mon": "glimmora"}


def test_a_reader_flagged_row_in_the_live_event_list() -> None:
    b = BattleRecord(1, "b-1", TEAM.names, BattleLog("b-1"), requested=[4, 1, 2], opponent_preview=PREVIEW)
    texts = ["D.C sent out Drag .", "HP Lost: Toxapex’s HP: 84% → 4701"]
    b.log.turns[1] = texts
    b.log.row_notes[1] = [(None, None, ()), (None, "opp", ())]
    b.log.votes[1] = [{"text": t, "read": "unread", "reason": "no known wording", "votes": {}, "snaps": []}
                      for t in texts]  # fmt: skip
    new = BattleEvents("b-1", TEAM, PREVIEW).update(b)
    assert new[1:] == [
        {"k": "unread", "text": texts[0], "category": "no known wording", "side": "opp"},
        {"k": "unread", "text": texts[1], "category": "no known wording", "label": "HP Lost", "side": "opp"},
    ]


def test_the_checker_refuses_a_bad_side_and_an_empty_label() -> None:
    good = {"k": "unread", "text": "x", "category": "no known wording", "label": "HP Lost", "side": "own"}
    assert problems(good) == []
    assert problems({**good, "side": "p2"}) == ["value:side"]
    assert problems({**good, "label": ""}) == ["value:label"]
    assert problems({**good, "label": "  "}) == ["value:label"]
    assert problems({**good, "label": 3}) == ["value:label"]
    assert problems({"k": "move", "side": "own", "mon": "x", "move": "y", "label": "Move"}) == ["extra:label"]


def test_a_send_out_wording_inside_a_labelled_row_says_nothing_about_the_side() -> None:
    assert "side" not in unread("Move: Mamoswine used Sent Out!")
    assert unread("D.C sent out Drag .")["side"] == "opp"
    assert unread("Move: The opposing Toxapex used Toxic!")["side"] == "opp"

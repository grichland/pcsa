"""Showdown's messages of the Reg M-D pool, mapped by hand (battle/showdown_events.py): each decision gives its LIVE
event through the real parser and converter, the event passes the LIVE checks, and each SW wording reads."""

from __future__ import annotations

import json
import re

import pytest

from pcsa.battle import game
from pcsa.battle.log_rows import RawRow
from pcsa.battle.showdown_events import LEFT_OUT, SHOWDOWN_EVENTS
from pcsa.events.live import Converter
from pcsa.events.live_check import problems
from pcsa.events.live_ids import Teams
from pcsa.phone.log_wording import check

SAMPLE = {"POKEMON": "Garchomp", "SOURCE": "the opposing Kingambit", "TARGET": "the opposing Kingambit",
          "ITEM": "Sitrus Berry", "MOVE": "Protect", "ABILITY": "Intimidate", "TEAM": "the opposing side",
          "NUMBER": "2", "STAT": "Attack", "TYPE": "Fire"}  # fmt: skip
WORDING_SAMPLE = {"MON": "Garchomp", "ITEM": "Sitrus Berry", "MOVE": "Protect", "ABILITY": "Intimidate",
                  "SIDE": "the opposing side", "N": "2", "STATS": "Attack", "TYPE": "Fire"}  # fmt: skip


def templates() -> list[dict]:
    raw = json.loads(game.asset_path("battle_text.json").read_text(encoding="utf-8"))
    rows = raw.get("entries") or next(v for v in raw.values() if isinstance(v, list))
    return [r for r in rows if (r["effect"], r["key"]) in SHOWDOWN_EVENTS]


def message(template: str, sample: dict[str, str], hole: str = r"\{([A-Z]+)[0-9]*\}") -> str:
    out = re.sub(hole, lambda m: sample[m[1]], template)
    return out[0].upper() + out[1:]


@pytest.mark.parametrize("row", templates(), ids=lambda r: f"{r['effect']}-{r['key']}")
def test_each_decision_gives_its_event(row: dict) -> None:
    text = message(row["template"], SAMPLE)
    event = Converter(Teams(("Garchomp", "Steelix"), ("Kingambit", "Roserade"))).row(RawRow("T1#0", 1, 0, text, "", text))
    kind, data = SHOWDOWN_EVENTS[(row["effect"], row["key"])]
    if kind == "unread":
        side = {"side": "opp"} if text.lower().startswith("the opposing") else {}  # a sure side, from the row
        assert event == {"k": "unread", "text": text, "category": data["category"], **side}
        assert problems(event) == []
    else:
        assert event["k"] == data["k"] and problems(event) == []


def test_the_hand_table_and_the_left_out_list_do_not_overlap() -> None:
    assert not set(SHOWDOWN_EVENTS) & set(LEFT_OUT)


def test_every_showdown_wording_reads() -> None:
    rows = json.loads(game.asset_path("log_wordings.json").read_text(encoding="utf-8"))["wordings"]
    showdown = [w["text"] for w in rows if w["id"].startswith("SW-")]
    assert len(showdown) == 240
    unread = [t for t in showdown if not check("", message(t, WORDING_SAMPLE, r"\{([A-Z]+)\}")).valid]
    assert unread == []


def test_examples_seen_in_the_table() -> None:
    convert = Converter(Teams(("Garchomp",), ("Kingambit",)))

    def row(text: str) -> dict:
        return convert.row(RawRow("T1#0", 1, 0, text, "", text))

    assert row("Wide Guard protected the opposing side!") == {"k": "side", "side": "opp", "effect": "wideguard",
                                                              "what": "start"}  # fmt: skip
    assert row("Quick Guard protected Garchomp!") == {"k": "blocked", "side": "own", "mon": "garchomp",
                                                      "effect": "quickguard"}  # fmt: skip
    assert row("It reduced the PP of the opposing Kingambit's Protect by 2!") == {
        "k": "pp", "side": "opp", "mon": "kingambit", "move": "protect", "lost": 2}  # fmt: skip
    assert row("The Sitrus Berry sharply raised Garchomp's Attack!")["by"] == 2

"""CG's anomaly count runs on across battles (its session's anomalies stay, the Builder's are per battle): a new
battle's first reply is not new, the battle's own are counted and named at its end (cg-summary.json, the run's
summary, `cg_battle_anomalies`), and a decision's notes carry the battle's count (`cg_anomalies`)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from pcsa.cg.adapter import CGPlayer
from pcsa.cg.anomalies import SHORT, Held, short
from pcsa.cg.fake_cg import FakeCG
from pcsa.common import log
from pcsa.decide.api import TeamPreviewRequest
from pcsa.live.decision_record import decision_request
from tests.cg.helpers import ENTRY, PREVIEW, START, TAG, TURN1, fresh_fake, problems, request, team
from tests.configs import cg_config

MOVE = {"kind": "move", "move": "makeitrain", "mega": False}
ZOROARK = {"source": "builder", "at": 16, "what": "opp zoroarkhisui enters while on the field"}


def session(at: int, move: str) -> dict:
    return {"source": "session", "at": at, "what": f"screen_offer move {move} not in the legal set"}


@pytest.fixture(autouse=True)
def _fake():
    fresh_fake()
    yield
    fresh_fake()
    log.configure(None, console=False)


def battle(player: CGPlayer, tag: str, preview_count: int, decision_count: int, status: list[dict]) -> dict:
    """One battle over the fake CG: its preview and one decision answered with these counts, then its end with this
    status list; the decision's notes."""
    player.transport.ensure()
    fake, start = FakeCG.instances[0], {**START, "battle": tag}
    player.battle_start(tag, team())
    fake.script["preview_request"] = {"picks": [0, 1, 2], "notes": {"anomalies": preview_count}}
    player.teampreview(TeamPreviewRequest(tag, team(), tuple(PREVIEW), 1e9, (start,)))
    fake.script[0] = {"seq": 0, "order": MOVE, "notes": {"anomalies": decision_count}}
    asked = replace(request(0, TURN1), battle_tag=tag, events=(start, *TURN1))
    notes = player.choose_move(replace(asked, live=decision_request(asked, "action"))).notes
    fake.anomalies = status
    player.battle_end(tag, "win", (start, *TURN1, {"k": "end", "result": "win"}))
    return notes


def events(folder: Path, name: str) -> list[dict]:
    lines = (folder / "events.jsonl").read_text(encoding="utf-8").splitlines()
    return [e for e in map(json.loads, lines) if e["event"] == name]


def test_a_new_battle_starts_from_what_earlier_battles_left_and_names_its_own(tmp_path: Path) -> None:
    """As run 20261204-222454: CG's session anomalies of battle 1 are in the count of every later battle's first
    reply; battle 2's own is the Builder's (Zoroark's Illusion); battle 3 starts at the session count, not at battle
    2's last count, and an anomaly raised by its preview is new."""
    log.configure(tmp_path, console=False)
    player = CGPlayer(cg_config(transport="inprocess", entry=ENTRY, timeout_s=2.0))
    first = battle(player, TAG, 0, 2, [session(5, "nastyplot"), session(7, "nastyplot")])
    second = battle(player, "b-two", 2, 3, [ZOROARK, session(5, "nastyplot"), session(7, "nastyplot")])
    third = battle(player, "b-three", 3, 3, [session(5, "nastyplot"), session(7, "nastyplot"), session(9, "moonblast")])
    assert [n["cg_anomalies"] for n in (first, second, third)] == [2, 1, 1]
    warned = [(e["battle"], e["anomalies"], e["new"], e["in_battle"]) for e in events(tmp_path, "cg_anomalies")]
    assert warned == [(TAG, 2, 2, 2), ("b-two", 3, 1, 1), ("b-three", 3, 1, 1)]  # not "5 new 5" at each preview
    named = [(e["battle"], e["count"], e["what"]) for e in events(tmp_path, "cg_battle_anomalies")]
    assert named == [
        (TAG, 2, ["session: screen_offer move nastyplot not in the legal set"] * 2),
        ("b-two", 1, ["builder: opp zoroarkhisui enters while on the field"]),
        ("b-three", 1, ["session: screen_offer move moonblast not in the legal set"]),
    ]
    summaries = {s["battle"]: s["anomalies"] for s in player.written}
    assert summaries["b-two"] == {"count": 1, "listed": [ZOROARK]}
    assert summaries["b-three"] == {"count": 1, "listed": [session(9, "moonblast")]}
    summary = player.run_summary()["cg"]
    assert summary["anomalies"] == 4 and {t: b["anomalies"] for t, b in summary["battles"].items()} == {
        TAG: 2, "b-two": 1, "b-three": 1}  # fmt: skip
    assert problems() == []


def test_a_battle_without_anomalies_warns_nothing_and_counts_none(tmp_path: Path) -> None:
    log.configure(tmp_path, console=False)
    player = CGPlayer(cg_config(transport="inprocess", entry=ENTRY, timeout_s=2.0))
    notes = battle(player, TAG, 0, 0, [])
    assert notes["cg_anomalies"] == 0 and player.written[-1]["anomalies"] == {"count": 0, "listed": []}
    assert events(tmp_path, "cg_anomalies") == [] and events(tmp_path, "cg_battle_anomalies") == []
    assert player.run_summary()["cg"]["anomalies"] == 0


def test_held_without_a_status_list_and_short_texts() -> None:
    """A status error (no list): the battle's anomalies are not named and the next battle starts from its last
    count; a CG that restarted holds none (CGPlayer._sync)."""
    held = Held([session(5, "nastyplot")], 1)
    assert held.of_battle({"error": "x"}) is None
    assert held.after({"error": "x"}, 3) == Held([session(5, "nastyplot")], 3)
    assert held.after({"anomalies": [ZOROARK, session(5, "nastyplot")]}, 2) == Held([session(5, "nastyplot")], 1)
    repeated = [session(5, "nastyplot")] * 2  # the same text twice is two anomalies
    assert Held(repeated[:1], 1).of_battle({"anomalies": repeated}) == repeated[:1]
    long = {"source": "python", "at": None, "what": "x" * 200}
    assert len(short([long])[0]) == SHORT and short([long])[0].endswith("...")
    assert len(short([session(i, "a") for i in range(20)])) == 10

"""tools/replay_decision.py on a small recorded battle: the request is found by seq, turn or order, the messages
before it are replayed with the orders played and the picks given, a fresh Server answers it, and the record of a
scorer run holds every option's leaf values per level, their likeliest choices and the same scores twice."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("champions_gym")

from pcsa.common.paths import repo_root  # noqa: E402
from tests.cg.helpers import START, TAG, TURN1, TURN2  # noqa: E402

CHECKPOINT = repo_root() / "assets" / "models" / "phase-b-w16-iter-00100.pt"
PLAYED = {"kind": "move", "mega": False, "move": "makeitrain"}


def tool():
    spec = importlib.util.spec_from_file_location("replay_decision", repo_root() / "tools" / "replay_decision.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def battle(tmp_path: Path) -> Path:
    """A battle folder: preview, a turn-1 request answered with Make It Rain, then the turn-2 request."""
    rows = [("sent", START), ("sent", {"v": "0.7", "battle": TAG, "type": "preview_request"}),
            ("received", {"picks": [0, 1, 2]}), ("sent", {"v": "0.7", "battle": TAG, "type": "events", "events": list(TURN1)}),
            ("sent", {"v": "0.7", "battle": TAG, "type": "decision_request", "seq": 0, "kind": "turn"}),
            ("received", {"seq": 0, "order": PLAYED, "notes": {"turn": 1}}),
            ("sent", {"v": "0.7", "battle": TAG, "type": "events", "events": list(TURN2)}),
            ("sent", {"v": "0.7", "battle": TAG, "type": "decision_request", "seq": 1, "kind": "turn"}),
            ("received", {"seq": 1, "order": PLAYED, "notes": {"turn": 2}})]  # fmt: skip
    folder = tmp_path / "run" / "battle-1"
    folder.mkdir(parents=True)
    text = "".join(json.dumps({"at": "2026-12-05T10:00:00", "dir": d, "message": m}) + "\n" for d, m in rows)
    (folder / "cg-messages.jsonl").write_text(text, encoding="utf-8")
    (folder / "battle_id.json").write_text(json.dumps({"battle_id": TAG}), encoding="utf-8")
    return folder


def test_the_request_is_replayed_after_the_orders_played(tmp_path: Path) -> None:
    rd = tool()
    folder = battle(tmp_path)
    assert rd.find_battle(TAG, runs=tmp_path) == folder
    ex = rd.exchanges(folder)
    target = rd.select(ex, seq=1)
    assert target == rd.select(ex, turn=2) == rd.select(ex, index=1) == len(ex) - 1
    messages = rd.prepared(ex, target)
    assert messages[0]["picks"] == [0, 1, 2] and messages[1]["replay"] is True
    assert messages[3]["played"] == PLAYED and messages[3]["replay"] is True
    assert "replay" not in messages[-1] and messages[-1]["seq"] == 1
    record = rd.run_one(messages, "plain", "lookahead@depth=1,worlds=2", None)
    assert record["replay_problems"] == [] and record["order"]["kind"] in ("move", "switch")
    assert record["actions"] and record["option_values"] and record["world_count"] >= 2
    assert rd.compare(record, ex[target]["reply"])["live_answer"] == "makeitrain"


def test_a_scorer_run_records_its_leaf_values_and_repeats(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    rd = tool()
    ex = rd.exchanges(battle(tmp_path))
    messages = rd.prepared(ex, rd.select(ex, seq=1))
    args = {"scorer": "pcsa.network.scorer:Scorer",
            "scorer_args": {"checkpoint": str(CHECKPOINT), "device": "cpu", "threads": 2, "history": 15}}  # fmt: skip
    name = "lookahead@depth=2,worlds=2,blend=0.5,budget_ms=0,threads=1"
    first, again = (rd.run_one(messages, "scorer", name, args) for _ in range(2))
    assert first["answered_by"] == "scorer" and first["depth_reached"] == 2 and first["replay_problems"] == []
    assert [a["score"] for a in first["actions"]] == [a["score"] for a in again["actions"]]
    searched = [o for o in first["option_values"] if o["levels"]]
    assert searched and all(o["levels"]["1"]["n"] > 0 for o in searched)
    assert any("2" in o["levels"] for o in searched)
    assert first["their_top"] and sum(t["odds"] for t in first["their_top"]) <= 1.0 + 1e-6

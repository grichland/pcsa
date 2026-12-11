"""Lookahead with a scorer, over the fake CG with scripted replies: a turn or replace reply with more than one legal
action that its search did not answer (no notes.search, CG's fallback mark, no scorer block) is logged as
`cg_search_failed` and counted in the battle's and the run's summaries; a searched reply, a single legal action, a
repeated reply and other players log nothing. A start-up failure with a scorer points at the scorer."""

from __future__ import annotations

import sys

import pytest

from pcsa.cg import adapter
from pcsa.cg.adapter import CGPlayer, search_failure
from pcsa.cg.fake_cg import FakeCG
from pcsa.cg.transport import CGError
from tests.cg.helpers import ENTRY, START, TAG, TURN1, TURN2, fresh_fake, preview, request
from tests.configs import cg_config

MOVE = {"kind": "move", "move": "makeitrain", "mega": False}
TURN = {"action": 0, "kind": "turn", "legal": [0, 1, 2, 3, 9, 10], "player": "lookahead@worlds=5", "turn": 1,
        "anomalies": 0, "corrections": 0}  # fmt: skip
SEARCHED = {"ms": 180.0, "steps": 378, "depth": 1, "world_count": 5, "actions": [], "chosen": 0, "closed": [],
            "worlds": [], "scorer": {"value": -0.1, "scale": [-1.0, 1.0], "blend": 0.8, "positions": 355,
                                     "notes": {"leaves": 300, "after": 66, "no_choice": 0, "history": [0, 3]}}}  # fmt: skip
FALLBACK = {"answered_by": "fallback", "reason": "scorer: RuntimeError: out of memory"}


@pytest.fixture(autouse=True)
def _fake():
    fresh_fake()
    yield
    fresh_fake()


@pytest.fixture
def warnings(monkeypatch) -> list[tuple[str, dict]]:
    seen: list[tuple[str, dict]] = []
    monkeypatch.setattr(adapter.log, "warning", lambda name, **data: seen.append((name, data)))
    return seen


def player(name: str = "lookahead@worlds=5", args: dict | None = None) -> CGPlayer:
    args = {"scorer": "pcsa.network.scorer:Scorer"} if args is None else args
    return CGPlayer(cg_config(transport="inprocess", entry=ENTRY, timeout_s=2.0, player=name, player_args=args))


def ask(p: CGPlayer, notes_by_seq: dict[int, dict]) -> None:
    """Each seq's reply with these notes, one request per turn (a retry for the later ones)."""
    p.teampreview(preview())
    for seq, notes in notes_by_seq.items():
        FakeCG.instances[-1].script = {seq: {"seq": seq, "order": MOVE, "notes": notes}}
        p.choose_move(request(seq, TURN1 if seq == 0 else TURN1 + TURN2, retry=seq > 1))


def test_a_reply_without_a_searched_result_is_logged(warnings) -> None:
    replace = {**TURN, "kind": "replace", "legal": [9, 10], "search": {**SEARCHED, "scorer": None}}
    ask(player(), {0: TURN, 1: {**TURN, "search": FALLBACK}, 2: replace})
    assert [name for name, _ in warnings] == ["cg_search_failed"] * 3
    assert [(d["seq"], d["turn"]) for _, d in warnings] == [(0, 1), (1, 1), (2, 1)]
    assert [d["says"] for _, d in warnings] == ["no notes.search",
                                                "answered_by fallback: scorer: RuntimeError: out of memory",
                                                "notes.search has no scorer block"]  # fmt: skip
    assert all(d["battle"] == "b-test" for _, d in warnings)


def test_a_searched_reply_and_replies_with_nothing_to_search_log_nothing(warnings) -> None:
    single = {**TURN, "legal": [0]}
    ask(player(), {0: {**TURN, "search": SEARCHED}, 1: single, 2: {**TURN, "repeated": True}, 3: {**TURN, "kind": None}})
    assert warnings == []


def test_other_players_log_nothing(warnings) -> None:
    ask(player(args={"builds": None}), {0: TURN})
    ask(player("tower", args={}), {0: TURN})
    assert warnings == [] and not adapter.startup.with_scorer(player("tower", args={}).cfg)


def test_failed_searches_are_counted_in_the_battle_and_run_summaries(warnings) -> None:
    p = player()
    ask(p, {0: TURN, 1: {**TURN, "search": FALLBACK}, 2: {**TURN, "search": SEARCHED}, 3: {**TURN, "search": FALLBACK}})
    p.battle_end(TAG, "loss", (START, *TURN1, *TURN2, {"k": "end", "result": "loss"}))
    says = f"answered_by fallback: {FALLBACK['reason']}"
    model = p.written[-1]["model"]
    assert model["search_failed"] == 3 and model["search_reasons"] == {"no notes.search": 1, says: 2}
    assert set(model) == {"search_failed", "search_reasons"} and p.run_summary()["cg"]["search_failed"] == 3
    assert ("cg_search_failures", {"battle": TAG, "failed": 3, "reasons": model["search_reasons"]}) in warnings
    clean = player()
    ask(clean, {0: {**TURN, "search": SEARCHED}})
    clean.battle_end(TAG, "win", (START, *TURN1, {"k": "end", "result": "win"}))
    assert clean.written[-1]["model"]["search_failed"] == 0 and clean.run_summary()["cg"]["search_failed"] == 0
    other = player("tower", args={})
    ask(other, {0: TURN})
    other.battle_end(TAG, "win", (START, *TURN1, {"k": "end", "result": "win"}))
    assert other.written[-1]["model"] == {} and "search_failed" not in other.run_summary()["cg"]


def test_a_start_failure_with_a_scorer_points_at_the_scorer(tmp_path) -> None:
    crash = [sys.executable, "-c", "import sys; sys.stderr.write('invalid load key\\n'); sys.exit(2)"]
    args = {"scorer": "pcsa.network.scorer:Scorer"}
    scored = CGPlayer(cg_config(command=crash, start_timeout_s=30.0, player="lookahead", player_args=args),
                      run_dir=tmp_path / "a")  # fmt: skip
    with pytest.raises(CGError, match=r"(?s)lookahead's scorer: cg.player_args.scorer, scorer_args.*invalid load key"):
        scored.start()
    plain = CGPlayer(cg_config(command=crash, start_timeout_s=30.0, player="tower"), run_dir=tmp_path / "b")
    with pytest.raises(CGError, match=r"^CG did not start: ") as raised:
        plain.start()
    assert "scorer" not in str(raised.value)


def test_search_failure_reads_only_the_notes() -> None:
    assert search_failure({}) is None and search_failure({**TURN, "legal": "all"}) is None
    assert search_failure({**TURN, "last_resort": True}) is None
    assert search_failure({**TURN, "search": {**SEARCHED, "answered_by": "search", "reason": None}}) is None
    assert search_failure({**TURN, "search": {**SEARCHED, **FALLBACK}}) == f"answered_by fallback: {FALLBACK['reason']}"
    for answered in ("single", "none"):  # SCORER.md 0.3: nothing to search, whatever `legal` says
        assert search_failure({**TURN, "search": {"answered_by": answered, "reason": None}}) is None

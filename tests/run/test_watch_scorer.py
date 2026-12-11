"""`pcsa watch` for CG's lookahead with a scorer: reply odds, the scorer's value as the win chance, the pair values
and the worlds, checked on real replies (tests/fixtures/watch_scorer_run, written by tests/run/make_scorer_fixture.py),
and a search that failed and was answered by max damage."""

from __future__ import annotations

import copy
import json
import re
import shutil
from pathlib import Path

import pytest

from pcsa.common import paths
from pcsa.run.watch import RunReader
from pcsa.run.watch_decisions import notes_view
from pcsa.run.watch_scorer import merged_odds, scorer_matrix, search_failed, win_chance, world_odds
from pcsa.run.watch_search import ROUND, reply_key, search_matrix

FIXTURES = paths.repo_root() / "tests" / "fixtures"
FIXTURE = FIXTURES / "watch_scorer_run"
RECORDS = sorted(FIXTURE.glob("battle-1/decisions/*.json"))
OLD = sorted(FIXTURES.glob("watch_search_run/battle-1/decisions/*.json"))
PLAYER = "lookahead@worlds=5,blend=0.8,rules=1"
FAILED = {"answered_by": "fallback", "reason": "scorer: RuntimeError: the scorer failed on purpose"}  # a real reply


def record_of(seq: int) -> dict:
    path = next(p for p in RECORDS if p.name.startswith(f"{seq:04d}-"))
    return json.loads(path.read_text(encoding="utf-8"))


def cg_of(seq: int) -> dict:
    return record_of(seq)["notes"]["cg"]


def view_of(seq: int) -> dict:
    cg = cg_of(seq)
    found = scorer_matrix(cg["search"], cg["view"], None, cg["action"])
    assert found is not None
    return found


def odds_by_hand(search: dict) -> dict:
    """Σ_w weight_w · (the world's odds of the reply, a move and its Mega variant added) / Σ_w weight_w."""
    total, out = 0.0, {}
    for world in search["worlds"]:
        total += world["weight"]
        for reply, p in zip(world["theirs"], world["odds"], strict=True):
            if reply is not None:
                key = reply_key(reply)
                out[key] = out.get(key, 0.0) + world["weight"] * p
    return {k: v / total for k, v in out.items()}


@pytest.fixture
def run(tmp_path: Path) -> Path:
    return Path(shutil.copytree(FIXTURE, tmp_path / "20261204-120000-scorer"))


# The fixture ----------------------------------------------------------------------------------------


def test_the_fixture_holds_real_scored_searches_a_replace_and_the_preview() -> None:
    kinds = [cg_of(s)["kind"] for s in range(len(RECORDS))]
    assert "turn" in kinds and "replace" in kinds and len(RECORDS) == 7  # noqa: PLR2004
    for seq in range(len(RECORDS)):
        cg = cg_of(seq)
        assert cg["player"].startswith(PLAYER) and cg["search"]["depth"] == 1
        assert cg["search"]["scorer"]["scale"] == [-1, 1] and cg["search"]["scorer"]["blend"] == 0.8  # noqa: PLR2004
        assert all(len(w["odds"]) == len(w["theirs"]) == len(w["opp_actions"]) for w in cg["search"]["worlds"])
    assert cg_of(0)["search"]["world_count"] == 10 and cg_of(3)["search"]["closed"]  # noqa: PLR2004
    preview = json.loads((FIXTURE / "battle-1" / "team_preview.json").read_text(encoding="utf-8"))
    assert preview["decision"]["picks"] and "view" in preview["cg"]
    assert sum(p.stat().st_size for p in FIXTURE.rglob("*") if p.is_file()) < 300_000  # noqa: PLR2004


@pytest.mark.parametrize("name", ["watch_scorer_run", "watch_search_run"])
def test_the_lookahead_fixtures_hold_no_machine_paths(name: str) -> None:
    for path in (FIXTURES / name).rglob("*"):
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            assert not re.search(r"[A-Za-z]:\\\\|[A-Za-z]:/|/Users/|/home/", text), path.name
    started = json.loads((FIXTURES / name / "events.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert started["event"] == "player_started" and started["status"]["player"].startswith("lookahead@")


# Reply odds -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("seq", [0, 2, 3, 4, 5, 6])
def test_the_merged_odds_sum_to_one_and_are_the_worlds_odds_by_weight(seq: int) -> None:
    search = cg_of(seq)["search"]
    odds, want = merged_odds(search), odds_by_hand(search)
    assert odds is not None and set(odds) == set(want)
    assert sum(odds.values()) == pytest.approx(1.0, abs=1e-6)
    for key, p in want.items():
        assert odds[key] == pytest.approx(p, abs=1e-9)


@pytest.mark.parametrize("seq", [0, 2, 3, 4, 5, 6])
def test_a_columns_probability_is_its_merged_odds_and_the_rest_is_left_out(seq: int) -> None:
    view, want = view_of(seq), odds_by_hand(cg_of(seq)["search"])
    shown = [p for p in view["p_cols"] if p is not None]
    for col, kind, p in zip(view["cols"], view["col_kind"], view["p_cols"], strict=True):
        assert (p is None) == (not col)
        if col:
            assert p == pytest.approx(want[(kind, col)], abs=1e-4)
    assert sum(shown) + view["p_left_out"] == pytest.approx(1.0, abs=1e-3)
    moves = [p for p, k in zip(view["p_cols"], view["col_kind"], strict=True) if k == "move" and p is not None]
    revealed = sum(view["shown"])
    assert moves[revealed:] == sorted(moves[revealed:], reverse=True)  # after the revealed: likeliest first


def test_the_world_share_is_kept_beside_the_odds() -> None:
    view, search = view_of(2), cg_of(2)["search"]
    total = sum(w["weight"] for w in search["worlds"])
    for col, kind, share in zip(view["cols"], view["col_kind"], view["col_share"], strict=True):
        if col:
            held = sum(w["weight"] for w in search["worlds"] if any(reply_key(t) == (kind, col) for t in w["theirs"]))
            assert share == pytest.approx(held / total, abs=1e-4)


def test_misaligned_or_bad_odds_count_nothing() -> None:
    reply = {"kind": "move", "move": "earthquake", "mega": False}
    assert world_odds({"theirs": [reply], "odds": [0.5, 0.5]}) is None
    assert world_odds({"theirs": [reply, None], "odds": [-1, 1]}) == {("move", "earthquake"): 0.0}
    assert merged_odds({"worlds": [{"weight": 1, "theirs": [reply]}]}) is None


# Values ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("seq", range(7))
def test_the_win_chance_is_the_scorer_value_mapped_from_its_scale(seq: int) -> None:
    record = record_of(seq)
    block = record["notes"]["cg"]["search"]["scorer"]
    lo, hi = block["scale"]
    view = notes_view(record["notes"], None, record)
    assert view is not None
    assert view["v"] == pytest.approx(2 * (block["value"] - lo) / (hi - lo) - 1, abs=1e-4)
    head = view["matrix"]["scorer"]
    assert head["win"] == pytest.approx((block["value"] - lo) / (hi - lo), abs=1e-4)
    assert head["win"] == pytest.approx((view["v"] + 1) / 2, abs=1e-4)
    assert view["fallback"] is False and view["why"] is None


def test_a_scale_other_than_minus_one_to_one_maps_to_the_same_win_chance() -> None:
    assert win_chance(0.25, (0.0, 1.0)) == 0.25 and win_chance(150, (0.0, 100.0)) == 1.0  # noqa: PLR2004
    search = copy.deepcopy(cg_of(3)["search"])
    search["scorer"].update(scale=[0, 2], value=1.5)
    view = scorer_matrix(search, cg_of(3)["view"])
    assert view is not None and view["scorer"]["win"] == 0.75 and view["scorer"]["v"] == 0.5  # noqa: PLR2004
    search["scorer"]["scale"] = [1, 1]
    assert scorer_matrix(search)["scorer"]["win"] is None  # type: ignore[index]


def cell_by_hand(world: dict, at: int, key: tuple) -> float | None:
    """The world's cell of action `at` against a reply: its variants (a move and its Mega variant) by their odds."""
    pairs = [(world["matrix"][at][k], world["odds"][k]) for k, t in enumerate(world["theirs"])
             if reply_key(t) == key and world["matrix"][at][k] is not None]  # fmt: skip
    if not pairs:
        return None
    total = sum(p for _, p in pairs)
    return sum(v * p for v, p in pairs) / total if total > 0 else sum(v for v, _ in pairs) / len(pairs)


@pytest.mark.parametrize("seq", [0, 2, 3, 6])
def test_a_cell_is_the_weighted_mean_of_the_worlds_pair_values(seq: int) -> None:
    search, view = cg_of(seq)["search"], view_of(seq)
    for j, (col, kind) in enumerate(zip(view["cols"], view["col_kind"], strict=True)):
        if not col:
            continue
        for at, action in enumerate(search["actions"]):
            total = weight = 0.0
            for world in search["worlds"]:
                value = cell_by_hand(world, at, (kind, col))
                if value is not None:
                    total += world["weight"] * value
                    weight += world["weight"]
            got = view["cells"][action["action"]][j]
            assert (got is None and not weight) or got == pytest.approx(total / weight, abs=1e-3)


def test_a_move_and_its_mega_variant_are_weighted_by_the_worlds_odds() -> None:
    plain = {"kind": "move", "move": "solarbeam", "mega": False}
    mega = {**plain, "mega": True}
    world = {"id": "c012-d0-r0", "weight": 1.0, "theirs": [plain, mega, None], "odds": [0.01, 0.92, 0.07],
             "matrix": [[0.9, -0.5, 0.1]], "scores": [0.0]}  # fmt: skip
    order = {"kind": "move", "move": "earthquake", "mega": False}
    search = {"actions": [{"action": 0, "order": order, "score": -0.4}], "worlds": [world], "chosen": 0,
              "scorer": {"value": 0.0, "scale": [-1, 1]}}  # fmt: skip
    view = scorer_matrix(search)
    assert view is not None and view["cols"][0] == "solarbeam"
    assert view["cells"][0][0] == pytest.approx((0.01 * 0.9 - 0.92 * 0.5) / 0.93, abs=1e-4)  # not (0.9 - 0.5) / 2
    world["odds"] = [0.0, 0.0, 1.0]  # odds of 0 for both variants: averaged plainly
    assert scorer_matrix(search)["cells"][0][0] == pytest.approx(0.2, abs=1e-4)  # type: ignore[index]
    assert search_matrix(search)["cells"][0][0] == pytest.approx(0.2, abs=1e-4)  # type: ignore[index]  # no scorer


def test_score_is_each_actions_blended_score_and_the_header_has_the_counts() -> None:
    view, search = view_of(0), cg_of(0)["search"]
    for action in search["actions"]:
        assert view["scores"][action["action"]] == round(action["score"], ROUND)  # rounded as the cells are
    assert view["scale"] == "scorer" and "probs" not in view and view["chosen"] == search["chosen"]
    head, block = view["scorer"], search["scorer"]
    for key in ("positions", "history", "replaced", "capped", "ended", "obs_ms", "scorer_ms", "blend"):
        assert head[key] == block[key]
    assert head["scale"] == [-1.0, 1.0] and view["lookahead"]["depth"] == 1
    assert head["notes"] is None or all(isinstance(v, float | list) for v in head["notes"].values())


def test_the_worlds_carry_their_win_chance_and_likeliest_replies() -> None:
    view, search = view_of(2), cg_of(2)["search"]
    raw = {w["id"]: w for w in search["worlds"]}
    for world in view["worlds"]["list"]:
        assert world["win"] == pytest.approx((raw[world["id"]]["value"] + 1) / 2, abs=1e-4)
        odds = [r["p"] for r in world["replies"]]
        assert odds == sorted(odds, reverse=True) and 0 < len(odds) <= 4 and sum(odds) <= 1 + 1e-3  # noqa: PLR2004
        assert all(r["kind"] in ("move", "switch") and r["name"] for r in world["replies"])


def test_a_replace_request_has_rows_no_columns_and_a_value() -> None:
    view = view_of(1)
    assert view["cols"] == [""] * 9 and view["p_cols"] is None and view["p_left_out"] is None
    assert [r for r in view["rows"] if r] == ["hippowdon", "dragonite"] and view["scorer"]["win"] is not None


@pytest.mark.parametrize("change", ["no odds", "zero odds", "zero weights"])
def test_a_search_without_usable_odds_shows_only_the_world_share(change: str) -> None:
    search = copy.deepcopy(cg_of(2)["search"])
    for world in search["worlds"]:
        if change == "no odds":
            del world["odds"]
        elif change == "zero odds":
            world["odds"] = [0.0] * len(world["theirs"])
        else:
            world["weight"] = 0
    view = scorer_matrix(search, cg_of(2)["view"])
    assert view is not None and view["p_cols"] is None and view["p_left_out"] is None
    assert any(c for c in view["cols"]) and view["scale"] == "scorer"
    if change != "zero weights":  # the worlds still count: their share and cells are shown, no replies with odds
        assert any(s for s in view["col_share"] if s) and any(v is not None for row in view["cells"] for v in row)
        assert all(not w["replies"] for w in view["worlds"]["list"])


# The page state -------------------------------------------------------------------------------------


def test_the_page_state_carries_the_scorer_matrix_and_a_win_chance_per_decision(run: Path) -> None:
    state = RunReader(run).state()
    matrix = state["decision"]["notes"]["matrix"]
    assert matrix["scale"] == "scorer" and matrix["p_cols"][0] is not None and matrix["worlds"]["list"]
    assert all(isinstance(d["notes"]["v"], float) for d in state["decisions"])  # the win-chance line
    assert all(d["notes"]["matrix"] is None for d in state["decisions"])
    assert len(json.dumps(state)) < 60_000  # noqa: PLR2004


@pytest.mark.parametrize("path", OLD, ids=lambda p: f"{p.parent.parent.parent.name}-{p.name}")
def test_a_reply_without_a_scorer_gives_the_payload_it_gave_before(path: Path) -> None:
    record = json.loads(path.read_text(encoding="utf-8"))
    view = notes_view(record["notes"], None, record)
    assert view is not None and view["fallback"] is False
    matrix = view["matrix"]
    if "search" in record["notes"]["cg"]:
        cg = record["notes"]["cg"]
        assert matrix == search_matrix(cg["search"], cg["view"], None, cg["action"])
        assert matrix is not None and matrix["scale"] == "lookahead" and matrix["p_cols"] is None
        assert view["v"] is None and "scorer" not in matrix and "p_left_out" not in matrix
        assert all("win" not in w and "replies" not in w for w in matrix["worlds"]["list"])


# A failed search ------------------------------------------------------------------------------------


def test_a_search_answered_by_max_damage_says_it_failed() -> None:
    record = record_of(1)
    record["notes"]["cg"]["search"] = dict(FAILED)
    view = notes_view(record["notes"], None, record)
    assert view is not None and view["fallback"] is True and view["matrix"] is None and view["v"] is None
    assert view["why"] == f"the search failed ({FAILED['reason']})"
    assert {"key": "fallback", "value": "max damage"} in view["rest"]


def test_only_a_fallback_note_says_the_search_failed() -> None:
    cg = copy.deepcopy(cg_of(1))
    assert search_failed(cg) is None and search_failed({**cg, "search": dict(FAILED)}) is not None
    del cg["search"]  # no note: not read as failed (lookahead without a scorer writes none on some replies)
    assert search_failed(cg) is None
    for answered in ("single", "none", "scorer"):
        assert search_failed({**cg, "search": {"answered_by": answered, "reason": None}}) is None
    for flag in ("repeated", "replayed", "last_resort"):  # answered without asking the player, as the adapter skips
        assert search_failed({**cg, flag: True, "search": dict(FAILED)}) is None
    assert search_failed({**cg, "kind": "preview", "search": dict(FAILED)}) is None


@pytest.mark.parametrize("flag", [None, "repeated", "replayed", "last_resort"])
def test_a_lookahead_reply_without_a_search_note_is_not_a_fallback(flag: str | None) -> None:
    for path in sorted(FIXTURES.glob("watch_search_run/battle-1/decisions/*.json"))[:2] + RECORDS[:2]:
        record = json.loads(path.read_text(encoding="utf-8"))
        cg = record["notes"]["cg"]
        del cg["search"]
        if flag:
            cg[flag] = True
        view = notes_view(record["notes"], None, record)
        assert view is not None and view["fallback"] is False and view["why"] is None and view["matrix"] is None


def test_a_search_that_scored_nothing_keeps_its_matrix_and_says_it_failed() -> None:
    record = record_of(3)
    record["notes"]["cg"]["search"].update(answered_by="fallback", reason="no action was scored")
    view = notes_view(record["notes"], None, record)
    assert view is not None and view["fallback"] is True and view["matrix"]["scale"] == "scorer"  # type: ignore[index]
    assert "no action was scored" in view["why"]


def test_the_page_shows_the_failed_search_of_the_newest_decision(run: Path) -> None:
    newest = run / "battle-1" / "decisions" / "0006-action.json"
    record = json.loads(newest.read_text(encoding="utf-8"))
    record["notes"]["cg"]["search"] = dict(FAILED)
    newest.write_text(json.dumps(record), encoding="utf-8")
    notes = RunReader(run).state()["decision"]["notes"]
    assert notes["fallback"] is True and notes["matrix"] is None and notes["why"].startswith("the search failed")


# A reply answered without a search -----------------------------------------------------------------


@pytest.mark.parametrize("answered", ["single", "none"])
def test_a_reply_answered_without_a_search_says_so_and_is_not_a_fallback(answered: str) -> None:
    """A forced replace with one Pokémon left: CG answers `single` with no search (run 20261204-151740, battle-1
    decision 5); the page says so in place of the matrix."""
    record = record_of(1)
    record["notes"]["cg"]["search"] = {"answered_by": answered, "reason": None}
    view = notes_view(record["notes"], None, record)
    assert view is not None and view["matrix"] is None and view["unsearched"] == answered
    assert view["fallback"] is False and view["why"] is None


def test_a_searched_or_failed_reply_is_not_unsearched() -> None:
    searched = notes_view(record_of(1)["notes"], None, record_of(1))
    failed = record_of(1)
    failed["notes"]["cg"]["search"] = dict(FAILED)
    assert searched is not None and searched["matrix"] is not None and searched["unsearched"] is None
    assert notes_view(failed["notes"], None, failed)["unsearched"] is None  # type: ignore[index]
    assert notes_view({"rule": "attack"})["unsearched"] is None  # type: ignore[index]


def test_the_page_names_the_action_played_without_a_search() -> None:
    script = (paths.repo_root() / "src" / "pcsa" / "run" / "static" / "matrix.js").read_text(encoding="utf-8")
    assert 'n.unsearched === "single"' in script and "One choice: Champions Gym answered without a search" in script

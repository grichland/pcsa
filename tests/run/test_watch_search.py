"""`pcsa watch` for CG's lookahead: the matrix, the opposing cards and the worlds from `notes.cg.search`, checked on
real replies (tests/fixtures/watch_search_run, written by tests/run/make_search_fixture.py)."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest

from pcsa.common import paths
from pcsa.run.watch import RunReader
from pcsa.run.watch_battle import battle_view
from pcsa.run.watch_belief import belief_index, belief_view
from pcsa.run.watch_decisions import notes_view
from pcsa.run.watch_search import (
    ROUND,
    replaced_worlds,
    reply_key,
    search_belief,
    search_matrix,
    search_of,
    worlds_view,
)

FIXTURE = paths.repo_root() / "tests" / "fixtures" / "watch_search_run"
RECORDS = sorted(FIXTURE.glob("battle-1/decisions/*.json"))


def cg_of(seq: int) -> dict:
    path = next(p for p in RECORDS if p.name.startswith(f"{seq:04d}-"))
    return json.loads(path.read_text(encoding="utf-8"))["notes"]["cg"]


def view_of(seq: int) -> dict:
    cg = cg_of(seq)
    found = search_matrix(cg["search"], cg["view"], None, cg["action"])
    assert found is not None
    return found


@pytest.fixture
def run(tmp_path: Path) -> Path:
    return Path(shutil.copytree(FIXTURE, tmp_path / "20261203-120000-lookahead"))


def expected_cell(search: dict, row: int, key: tuple[str, str]) -> float | None:
    """The weighted mean over the worlds holding `key` of their cell (a move and its Mega variant averaged)."""
    at = [a["action"] for a in search["actions"]].index(row)
    total = weight = 0.0
    for world in search["worlds"]:
        values = [world["matrix"][at][j] for j, t in enumerate(world["theirs"]) if reply_key(t) == key]
        values = [v for v in values if v is not None]
        if values:
            total += world["weight"] * sum(values) / len(values)
            weight += world["weight"]
    return total / weight if weight else None


# The fixture ----------------------------------------------------------------------------------------


def test_the_fixture_holds_real_lookahead_searches_of_the_kinds_the_page_draws() -> None:
    first, closed, later = cg_of(0)["search"], cg_of(3)["search"], cg_of(4)["search"]
    member = first["worlds"][0]["three"][0]
    assert member["dropped"] == [] and {"choice_lock", "leftovers", "speed"} <= set(member["reasons"])  # this CG's
    assert first["world_count"] == 10 and len(first["worlds"]) == 10  # only their lead out
    assert closed["closed"] == [{"action": 3, "rule": "null_move"}]
    assert {w["id"] for w in closed["worlds"]} != {w["id"] for w in later["worlds"]}
    assert all(cg_of(s)["player"] == "lookahead@depth=2,rules=1" for s in range(7))


# The matrix -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("path", RECORDS, ids=lambda p: p.name)
def test_every_rows_score_is_its_actions_score(path: Path) -> None:
    cg = json.loads(path.read_text(encoding="utf-8"))["notes"]["cg"]
    view = search_matrix(cg["search"], cg["view"], None, cg["action"])
    assert view is not None and view["scale"] == "lookahead"
    for action in cg["search"]["actions"]:
        score = action["score"]
        assert view["scores"][action["action"]] == (None if score is None else round(score, ROUND))  # as the cells
        assert view["legal"][action["action"]] and view["rows"][action["action"]]
    assert view["chosen"] == view["played"] == cg["search"]["chosen"] == cg["action"]
    assert view["probs"] is None and view["p_cols"] is None and view["mega_p"] is None
    assert len(view["cells"]) == 11 and all(len(line) == 9 for line in view["cells"])


@pytest.mark.parametrize("seq", [0, 2, 3, 6])
def test_a_cell_is_the_weighted_mean_over_the_worlds_that_hold_the_reply(seq: int) -> None:
    search, view = cg_of(seq)["search"], view_of(seq)
    for j, (col, kind) in enumerate(zip(view["cols"], view["col_kind"], strict=True)):
        if not col:
            continue
        for action in search["actions"]:
            want = expected_cell(search, action["action"], (kind, col))
            got = view["cells"][action["action"]][j]
            assert (got is None and want is None) or got == pytest.approx(want, abs=1e-3)


def test_a_move_and_its_mega_variant_are_one_column() -> None:
    search, view = cg_of(0)["search"], view_of(0)
    megas = {t["move"] for w in search["worlds"] for t in w["theirs"] if t and t.get("mega")}
    assert megas and all(view["cols"].count(m) <= 1 for m in megas)
    assert view["col_kind"] == ["move"] * 4 + ["switch"] * 5


def test_a_columns_share_is_the_weight_of_the_worlds_holding_it() -> None:
    search, view = cg_of(3)["search"], view_of(3)
    total = sum(w["weight"] for w in search["worlds"])
    for col, kind, share in zip(view["cols"], view["col_kind"], view["col_share"], strict=True):
        if not col:
            assert share is None
            continue
        held = sum(w["weight"] for w in search["worlds"] if any(reply_key(t) == (kind, col) for t in w["theirs"]))
        assert share == pytest.approx(held / total, abs=1e-4)
    assert view["col_share"][:4] == sorted(view["col_share"][:4], reverse=True)  # nothing revealed yet: by share


def test_revealed_moves_come_first_and_the_rest_are_marked_believed() -> None:
    view = view_of(5)  # Swampert has shown Yawn and Stealth Rock
    assert view["cols"][:2] == ["yawn", "stealthrock"] and view["shown"][:4] == [True, True, False, False]
    assert view["believed"][:4] == [False, False, True, True] and view["lookahead"]["left_out"] == 1


def test_a_switch_column_is_a_species_they_can_send_in() -> None:
    view = view_of(6)
    assert view["cols"][4] == "swampert" and view["col_labels"][4] == "Swampert" and view["col_share"][4] == 1.0
    assert view["col_legal"] == [True] * 5 + [False] * 4


def test_a_rule_closed_action_is_a_named_row_with_its_rule_and_no_cells() -> None:
    view = view_of(3)
    assert view["rows"][3] == "thunderpunch" and view["row_labels"][3] == "Thunder Punch"
    assert view["legal"][3] and view["rule_closed"][3] and view["closed_rule"][3] == "null_move"
    assert view["scores"][3] is None and all(x is None for x in view["cells"][3])
    assert view["rule_closed"].count(True) == 1


def test_a_replace_request_has_rows_and_no_columns() -> None:
    view = view_of(1)
    assert [r for r in view["rows"] if r] == ["dragonite", "primarina"] and view["cols"] == [""] * 9
    assert view["scores"][9] == round(cg_of(1)["search"]["actions"][0]["score"], ROUND)


def test_the_header_says_how_the_search_ran() -> None:
    head = view_of(0)["lookahead"]
    search = cg_of(0)["search"]
    assert head["ms"] == search["ms"] and head["steps"] == search["steps"]
    assert head["depth"] == 2 and head["world_count"] == 10


# Worlds ---------------------------------------------------------------------------------------------


def test_the_worlds_are_listed_by_weight_with_their_three() -> None:
    worlds = worlds_view(cg_of(4)["search"])
    weights = [w["weight"] for w in worlds["list"]]
    assert weights == sorted(weights, reverse=True) and sum(w["share"] for w in worlds["list"]) == pytest.approx(1)
    assert all(len(w["three"]) == 3 for w in worlds["list"]) and worlds["list"][0]["three"][0]["name"] == "Meganium"
    assert worlds["passed_over"] == sum(m["passed_over"] for w in cg_of(4)["search"]["worlds"] for m in w["three"])
    assert worlds["reasons"] == {"move": 8} and worlds["replaced"] is None


def test_a_redrawn_world_is_the_same_world_and_only_a_lost_three_or_draw_is_gone() -> None:
    gone, changed = replaced_worlds(cg_of(4)["search"], cg_of(3)["search"])
    assert gone == []  # every id that changed kept its c<three>-d<draw>: a reveal redrew a build
    assert [(c["from"], c["to"]) for c in changed] == [
        ("c013-d1-r0", "c013-d1-r1"), ("c123-d0-r0", "c123-d0-r4"), ("c134-d0-r0", "c134-d0-r2"),
        ("c135-d0-r0", "c135-d0-r1"),
    ]  # fmt: skip
    assert all(c["redrawn"] and c["repair"] is None for c in changed)
    gone, changed = replaced_worlds(cg_of(3)["search"], cg_of(2)["search"])  # their second Pokémon came in
    assert gone == ["c012-d0-r0", "c014-d0-r0", "c015-d0-r0", "c124-d0-r0", "c125-d0-r0", "c145-d0-r0"]
    assert changed == []
    assert replaced_worlds(cg_of(4)["search"], cg_of(4)["search"]) == ([], [])
    assert replaced_worlds(cg_of(4)["search"], None) == (None, [])


# The opposing cards ---------------------------------------------------------------------------------


def test_build_shares_come_from_the_worlds_that_bring_the_species() -> None:
    search = cg_of(0)["search"]
    belief = {e["species"]: e for e in search_belief(search)}
    assert belief["meganium"]["brought"] == 1.0 and belief["meganium"]["lead"] is None
    brought = sum(w["weight"] for w in search["worlds"] if any(m["mon"] == "gholdengo" for m in w["three"]))
    assert belief["gholdengo"]["brought"] == pytest.approx(brought)
    for entry in belief.values():
        assert entry["source"] == "worlds" and sum(p for _, p in entry["item"]) <= 1 + 1e-6
        assert len(entry["moves"]) <= 8 and all(0 < p <= 1 for _, p in entry["moves"])
    assert sum(e["brought"] for e in belief.values()) == pytest.approx(3.0)  # three in every world


def test_a_null_item_or_ability_is_left_out_and_no_item_is_kept() -> None:
    search = {"actions": [], "worlds": [
        {"id": "a", "weight": 0.5, "three": [{"mon": "garchomp", "item": None, "ability": None, "moves": ["earthquake"]}]},
        {"id": "b", "weight": 0.5, "three": [{"mon": "garchomp", "item": "", "ability": "roughskin", "moves": []}]},
    ]}  # fmt: skip
    entry = search_belief(search)[0]
    assert entry["item"] == [["", 0.5]] and entry["ability"] == [["roughskin", 0.5]]
    assert entry["moves"] == [["earthquake", 0.5]]


def test_a_revealed_fact_still_replaces_the_worlds_guess() -> None:
    cg = cg_of(5)
    index = belief_index(search_belief(cg["search"]))
    swampert = next(m for m in cg["view"]["opp"] if m["species"] == "swampert")
    shown = belief_view(index["swampert"], swampert, {})
    assert shown is not None and shown["source"] == "worlds"
    assert not {"yawn", "stealthrock"} & {m["id"] for m in shown["moves"]}
    assert belief_view({"brought": 0.5}, None, {})["source"] == "network"  # type: ignore[index]


# Wiring ---------------------------------------------------------------------------------------------


def test_a_lookahead_record_draws_its_search_and_a_network_record_is_unchanged() -> None:
    cg = cg_of(3)
    view = notes_view({"cg": cg}, None, "/choose move earthquake", {})
    assert view is not None and view["matrix"]["scale"] == "lookahead" and view["v"] is None  # type: ignore[index]
    assert view["ms"] == cg["search"]["ms"] and view["p"] is None and view["rule"] == "lookahead@depth=2,rules=1"
    neural = json.loads((paths.repo_root() / "tests/fixtures/watch_run/battle-1/decisions/0002-action.json")
                        .read_text(encoding="utf-8"))  # fmt: skip
    both = copy.deepcopy(neural["notes"])
    both["cg"]["search"] = cg["search"]
    plain = notes_view(neural["notes"], None, neural["order"], neural)
    assert plain is not None and notes_view(both, None, neural["order"], neural) == plain


def test_the_page_state_carries_the_folded_matrix_cards_and_worlds(run: Path) -> None:
    state = RunReader(run).state()
    matrix = state["decision"]["notes"]["matrix"]
    assert matrix["scale"] == "lookahead" and matrix["chosen"] == 10
    gone, changed = replaced_worlds(cg_of(6)["search"], cg_of(5)["search"])
    assert matrix["worlds"]["replaced"] == gone and matrix["worlds"].get("changed", []) == changed
    assert [c["name"] for c in state["foes"]] == ["Meganium", "Swampert", "Hydreigon"]
    assert all(f["belief"]["source"] == "worlds" for f in state["foes"])
    assert all(d["notes"]["matrix"] is None for d in state["decisions"])  # the list stays light
    payload = json.dumps(state)
    assert '"points"' not in payload and '"nature"' not in payload  # no world's raw builds or matrix are sent
    assert len(payload) < 60_000


def test_replaced_worlds_compare_the_newest_record_with_the_one_before(run: Path) -> None:
    for name in ("0005-action.json", "0006-action.json"):
        (run / "battle-1" / "decisions" / name).unlink()
    worlds = battle_view(run, {"index": 1}, "battle")["decision"]["notes"]["matrix"]["worlds"]
    gone, changed = replaced_worlds(cg_of(4)["search"], cg_of(3)["search"])
    assert worlds["replaced"] == gone == [] and worlds["changed"] == changed and len(changed) == 4  # noqa: PLR2004


def test_the_record_keeps_the_search_whole_and_the_decision_event_leaves_it_out(tmp_path: Path) -> None:
    from pcsa.live.decision_record import event_notes
    from pcsa.run.recorder import Recorder

    notes = {"cg_ms": 12.0, "cg": cg_of(0)}
    assert set(event_notes(notes)) == {"cg_ms"}
    recorder = Recorder(tmp_path / "run")
    try:
        path = recorder.write_json("battle-1/decisions/0000-action.json", {"notes": notes})
    finally:
        recorder.close()
    assert json.loads(path.read_text(encoding="utf-8"))["notes"]["cg"]["search"] == cg_of(0)["search"]


# Malformed notes ------------------------------------------------------------------------------------


BAD = [None, 3, "x", [], {}, {"actions": None}, {"actions": "x"}, {"actions": [None, 1, {"action": "2"}]},
       {"actions": [{"action": 99, "score": 1}]}, {"actions": [], "closed": [{"action": 30}]}]  # fmt: skip


@pytest.mark.parametrize("bad", BAD, ids=range(len(BAD)))
def test_a_malformed_note_gives_none_or_an_empty_part(bad) -> None:
    assert search_matrix(bad, None) is None
    assert search_belief(bad) == [] and worlds_view(bad)["list"] == []
    assert search_of({"search": bad}) in (None, bad)


def test_a_partial_note_keeps_what_it_can() -> None:
    search = copy.deepcopy(cg_of(3)["search"])
    search["worlds"][0]["matrix"] = [[1.0]]  # wrong shape: its cells are skipped, its share counted
    search["worlds"][1]["weight"] = "heavy"
    search["worlds"][2]["theirs"] = None
    search["worlds"].append("not a world")
    del search["ms"]
    view = search_matrix(search, {"own": "x", "opp": [None]}, None, None)
    assert view is not None and view["lookahead"]["ms"] is None
    assert view["rows"][3] == "" and not view["legal"][3]  # closed, and no view to name it
    assert view["scores"][1] == round(search["actions"][1]["score"], ROUND)
    assert search_belief(search) and worlds_view(search)["list"][-1]["weight"] == 0.0
    gone = search_matrix({"actions": [{"action": 1, "order": {"kind": "move", "move": "earthquake"}, "score": None}],
                          "worlds": None, "chosen": "x"})  # fmt: skip
    assert gone is not None and gone["cols"] == [""] * 9 and gone["chosen"] is None

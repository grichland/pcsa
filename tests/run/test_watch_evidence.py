"""`pcsa watch` and lookahead's evidence checks: speed-repaired builds, dropped facts, exclusion kinds and world ids
matched on their `c<three>-d<draw>` part, checked on real simulated replies (tests/fixtures/watch_evidence, written by
tests/run/make_evidence_fixture.py) and on the recorded battles, whose replies carry none of them."""

from __future__ import annotations

import copy
import json
import re
import shutil
from pathlib import Path

import pytest

from pcsa.common import paths
from pcsa.run.watch import RunReader
from pcsa.run.watch_belief import belief_view
from pcsa.run.watch_evidence import fact_view, match_worlds, member_extras, repaired_of, stable_id
from pcsa.run.watch_scorer import scorer_matrix
from pcsa.run.watch_search import replaced_worlds, search_belief, worlds_view

FIXTURES = paths.repo_root() / "tests" / "fixtures"
REPLIES = json.loads((FIXTURES / "watch_evidence" / "replies.json").read_text(encoding="utf-8"))
BEFORE, AFTER = REPLIES["repair"]
DROPPED = REPLIES["dropped"]
RECORDED = sorted(FIXTURES.glob("watch_scorer_run/battle-1/decisions/*.json")) + sorted(
    FIXTURES.glob("watch_search_run/battle-1/decisions/*.json")
)
NEW_KINDS = {"choice_lock", "entry", "leftovers", "life_orb", "rocky_helmet", "speed"}


def members(search: dict) -> list[dict]:
    return [m for w in search["worlds"] for m in w["three"]]


def shown_members(search: dict) -> list[dict]:
    return [m for w in worlds_view(search)["list"] for m in w["three"]]


# The fixture ----------------------------------------------------------------------------------------


def test_the_fixture_holds_a_repair_a_changed_suffix_and_a_dropped_fact_as_cg_wrote_them() -> None:
    repaired = [m for m in members(AFTER) if "repaired" in m]
    assert repaired and set(repaired[0]["repaired"]) == {"nature_before", "points_before", "nature", "points",
                                                         "donor"}  # fmt: skip
    assert repaired[0]["points"] == repaired[0]["repaired"]["points"] != repaired[0]["repaired"]["points_before"]
    suffix = {stable_id(w["id"]): w["id"].rsplit("-s", 1)[1] for w in BEFORE["worlds"] if "-s" in w["id"]}
    kept = [w["id"] for w in AFTER["worlds"] if stable_id(w["id"]) in suffix]
    assert any(not i.endswith(suffix[stable_id(i)]) for i in kept)  # the same world, its -s suffix changed
    assert any(m["dropped"] for m in members(DROPPED)) and REPLIES["player"].endswith(",rowsfirst=1")
    assert set(members(DROPPED)[0]["reasons"]) >= NEW_KINDS
    raw = (FIXTURES / "watch_evidence" / "replies.json").read_bytes()
    assert len(raw) < 100_000 and b"\r" not in raw and not re.search(rb"[A-Za-z]:[\\/]|/Users/|/home/", raw)  # noqa: PLR2004


# World members --------------------------------------------------------------------------------------


def test_a_repaired_member_shows_its_nature_and_speed_points_before_and_after() -> None:
    raw = next(m for m in members(AFTER) if "repaired" in m)
    shown = next(m for m in shown_members(AFTER) if "repaired" in m)
    repair = raw["repaired"]
    assert shown["repaired"] == {
        "nature_before": repair["nature_before"].title(),
        "nature_after": repair["nature"].title(),
        "spe_before": repair["points_before"][5],
        "spe_after": repair["points"][5],
        "spread_before": repair["points_before"],
        "spread_after": repair["points"],
        "donor": None,
    }
    assert not shown["given"]  # a repaired build is never flagged as one the table holds: the page reads `repaired`


def test_a_donor_stat_is_named_and_a_malformed_repair_keeps_what_it_can() -> None:
    raw = {"repaired": {"nature_before": "jolly", "points_before": [2, 32, 0, 0, 0, 32], "nature": "adamant",
                        "points": [10, 32, 0, 0, 0, 24], "donor": "hp"}}  # fmt: skip  # donor as CG writes it
    assert repaired_of(raw) == {"nature_before": "Jolly", "nature_after": "Adamant", "spe_before": 32,
                                "spe_after": 24, "spread_before": [2, 32, 0, 0, 0, 32],
                                "spread_after": [10, 32, 0, 0, 0, 24], "donor": "HP"}  # fmt: skip
    odd = repaired_of({"repaired": {"points": [1, 2], "nature": 3, "donor": 9}})
    assert odd == {"nature_before": None, "nature_after": None, "spe_before": None, "spe_after": None,
                   "spread_before": None, "spread_after": None, "donor": None}  # fmt: skip
    assert repaired_of({"repaired": None}) is None and repaired_of({"repaired": "yes"}) is None


def test_dropped_facts_are_listed_with_their_kind() -> None:
    shown = [m for m in shown_members(DROPPED) if "dropped" in m]
    raw = [m for m in members(DROPPED) if m["dropped"]]
    assert len(shown) == len(raw) and shown[0]["dropped"] == [fact_view(f) for f in raw[0]["dropped"]]
    assert fact_view("choice_lock") == {"fact": "choice_lock", "kind": "choice_lock", "what": None}
    assert fact_view("entry:intimidate") == {"fact": "entry:intimidate", "kind": "entry", "what": "Intimidate"}
    assert member_extras({"dropped": ["life_orb_sf", 3, "", None]}) == {
        "dropped": [{"fact": "life_orb_sf", "kind": "life_orb_sf", "what": None}]
    }


def test_the_exclusion_kinds_are_counted_by_their_names_in_the_notes() -> None:
    worlds = worlds_view(DROPPED)
    want: dict[str, int] = {}
    for member in members(DROPPED):
        for kind, n in member["reasons"].items():
            want[kind] = want.get(kind, 0) + n
    assert worlds["reasons"] == {k: n for k, n in want.items() if n} and set(worlds["reasons"]) & NEW_KINDS


@pytest.mark.parametrize("path", RECORDED, ids=lambda p: f"{p.parent.parent.parent.name}-{p.name}")
def test_a_member_without_a_repair_or_dropped_fact_adds_no_key(path: Path) -> None:
    search = json.loads(path.read_text(encoding="utf-8"))["notes"]["cg"]["search"]
    stripped = copy.deepcopy(search)
    for member in members(stripped):
        member.pop("dropped", None)
        for kind in NEW_KINDS:
            member["reasons"].pop(kind, None)
    assert worlds_view(search) == worlds_view(stripped)  # dev4's empty fields give the earlier payload
    assert all(set(m) == {"species", "name", "shown", "item", "given"} for m in shown_members(search))
    assert search_belief(search) == search_belief(stripped)


# World ids ------------------------------------------------------------------------------------------


def test_worlds_are_matched_on_their_three_and_draw_so_a_new_repair_is_the_same_world() -> None:
    gone, changed = replaced_worlds(AFTER, BEFORE)
    assert gone == []
    by_from = {c["from"]: c for c in changed}
    for world in BEFORE["worlds"]:
        after = next(w["id"] for w in AFTER["worlds"] if stable_id(w["id"]) == stable_id(world["id"]))
        assert (world["id"] in by_from) == (after != world["id"])
    moved = next(c for c in changed if c["from"].endswith("-s08de"))
    assert moved["repair"] == "changed" and moved["to"].endswith("-sf732")


@pytest.mark.parametrize(
    ("before", "after", "redrawn", "repair"),
    [
        ("c013-d0-r0", "c013-d0-r1", True, None),
        ("c013-d0-r0", "c013-d0-r0-s3fa1", False, "new"),
        ("c013-d0-r2-s3fa1", "c013-d0-r2-s0b2c", False, "changed"),
        ("c013-d0-r2-s3fa1", "c013-d0-r3", True, "removed"),
    ],
)
def test_an_id_change_says_whether_the_world_was_redrawn_or_repaired(before, after, redrawn, repair) -> None:
    gone, changed = match_worlds([after, "c124-d0-r0"], [before, "c245-d0-r0"])
    assert gone == ["c245-d0-r0"] and changed == [{"from": before, "to": after, "redrawn": redrawn, "repair": repair}]


def test_an_id_of_another_form_is_matched_whole() -> None:
    assert stable_id("world-7") == "world-7" and stable_id("c013-d2-r0-s00ff") == "c013-d2"
    assert match_worlds(["world-7"], ["world-7", "world-8"]) == (["world-8"], [])


# The opposing cards ---------------------------------------------------------------------------------


def test_the_card_says_how_many_worlds_repaired_its_build_and_which_facts_were_dropped() -> None:
    entries = {e["species"]: e for e in search_belief(AFTER)}
    repaired = {m["mon"] for m in members(AFTER) if "repaired" in m}
    for species, entry in entries.items():
        assert ("repaired" in entry) == (species in repaired)
    entry = entries[next(iter(repaired))]
    held = sum(w["weight"] for w in AFTER["worlds"] if any(m["mon"] in repaired for m in w["three"]))
    weight = sum(w["weight"] for w in AFTER["worlds"] for m in w["three"] if m.get("repaired"))
    assert entry["repaired"]["share"] == pytest.approx(weight / held, abs=1e-4)
    assert entry["repaired"]["repairs"][0]["spe_after"] == 24  # noqa: PLR2004
    shown = belief_view(entry, None, {})
    assert shown is not None and shown["repaired"] == entry["repaired"] and "dropped" not in shown
    dropped = next(e for e in search_belief(DROPPED) if "dropped" in e)
    assert belief_view(dropped, None, {})["dropped"][0]["fact"] == "choice_lock"  # type: ignore[index]
    assert "repaired" not in belief_view({**entry, "source": "network"}, None, {})  # type: ignore[operator]


# The page -------------------------------------------------------------------------------------------


@pytest.fixture
def run(tmp_path: Path) -> Path:
    """The scorer fixture with the simulated repair pair as its last two searches (only their worlds differ)."""
    target = Path(shutil.copytree(FIXTURES / "watch_scorer_run", tmp_path / "20261204-130000-evidence"))
    for name, search in (("0005-action.json", BEFORE), ("0006-action.json", AFTER)):
        path = target / "battle-1" / "decisions" / name
        record = json.loads(path.read_text(encoding="utf-8"))
        record["notes"]["cg"]["search"] = search
        path.write_text(json.dumps(record), encoding="utf-8")
    return target


def test_the_page_state_carries_repairs_and_the_redrawn_or_repaired_worlds(run: Path) -> None:
    state = RunReader(run).state()
    worlds = state["decision"]["notes"]["matrix"]["worlds"]
    assert worlds["replaced"] == [] and worlds["changed"] == replaced_worlds(AFTER, BEFORE)[1]
    assert any("repaired" in m for w in worlds["list"] for m in w["three"])
    payload = json.dumps(state)
    assert '"points"' not in payload and '"nature"' not in payload  # still no world's raw build
    assert len(payload) < 60_000  # noqa: PLR2004
    assert scorer_matrix(AFTER) is not None and scorer_matrix(DROPPED) is not None

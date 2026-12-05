"""The builds sweep's team layer (tools/builds_teams.py) and its O export (tools/builds_teams_o.py): the same six met
again without contradicting confirmed parts is one team, contradicting confirmed items split it; who they brought
and led comes from the battle's events; an opponent's forfeit is an appearance, neither a win nor a loss; no team
carries a weight (CG alone decides weights from the facts); every exported alternative is legal, its shares sum to
1 and a joint choice with six items exists; the committed files are what the export writes; an item one battle ruled out and another confirmed splits a team; the builds of
the battles that brought a member outweigh unbrought guesses; CG's "forfeit" is the opponent's; an unknown outcome
comes from our rating; the O file follows section O's agreed format and its confirmed parts are in every
alternative. Skipped when champions_gym (the installed wheel) is not importable."""

from __future__ import annotations

import copy
import importlib
import json
import sys
from pathlib import Path

import pytest

cg = pytest.importorskip("champions_gym")

from pcsa.common.paths import repo_root  # noqa: E402

A, B = "20261204T100000-aaaaaaaa", "20261205T100000-bbbbbbbb"


def _tool(name: str):
    """A module of tools/ (they import one another by name, from that folder)."""
    tools = str(repo_root() / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    return importlib.import_module(name)


@pytest.fixture(scope="module")
def lex():
    return _tool("builds_common").Lex()


def _pool_team() -> list[dict]:
    """The first team of CG's shipped pool whose six sets are complete, as builds."""
    common = _tool("builds_common")
    team = next(t for t in common.pool_teams() if isinstance(t, list) and all(len(s["moves"]) == 4 for s in t))
    return [common.from_teams_set(s) for s in team]


def _records(bid: str, team: list[dict], confirmed: dict | None = None, brought: tuple = (0, 1, 2)) -> dict:
    """A battle's six store records, each with its pool build at share 1; `confirmed`: slot -> confirmed parts."""
    to_id = _tool("builds_common").to_id
    out = {}
    for slot, b in enumerate(team):
        c = {"moves": [], "item": None, "item_how": None, "ability": None, "mega": None,
             "speed": {"min_speed": None, "max_speed": None}, **(confirmed or {}).get(slot, {})}  # fmt: skip
        source = dict.fromkeys(("moves", "item", "ability", "nature", "points"), "pool")
        out[f"{bid}/{to_id(b['species'])}"] = {
            "battle_id": bid, "date": f"{bid[:4]}-{bid[4:6]}-{bid[6:8]}", "slot": slot, "species": b["species"],
            "brought": slot in brought, "confirmed": c,
            "builds": [{"share": 1.0, **b, "source": source, "reason": "test"}], "reviewed_by": "test",
        }  # fmt: skip
    return out


def _store(*battles: dict) -> dict:
    records: dict = {}
    for b in battles:
        records |= b
    return {"schema": "pcsa-builds-md/1", "records": records}


def test_the_same_six_met_twice_without_contradiction_is_one_team(tmp_path: Path, lex) -> None:
    teams = _tool("builds_teams")
    team = _pool_team()
    first = _records(A, team, {0: {"item": team[0]["item"]}})
    again = _records(B, list(reversed(team)), {5: {"moves": team[0]["moves"][:2]}})  # same six, another order
    doc = teams.build_doc(_store(first, again), lex, runs=tmp_path / "none")
    assert len(doc["teams"]) == 1
    t = doc["teams"][0]
    assert t["stats"]["appearances"] == 2 and [b["battle_id"] for b in t["battles"]] == [A, B]
    assert "~" not in t["id"] and t["id"] == "-".join(sorted(k.split("/")[1] for k in first))
    assert t["members"][0]["records"] == [f"{A}/{k.split('/')[1]}" for k in first][:1] + [
        f"{B}/{list(first)[0].split('/')[1]}"
    ]
    shown = t["members"][0]["confirmed"]
    assert shown["item"] and len(shown["moves"]) == 2  # confirmed parts accumulate across the battles
    assert t["battles"][1]["brought"] == [5, 4, 3]  # B's preview slots 0..2 are members 5, 4, 3


def test_contradicting_confirmed_items_split_the_same_six(tmp_path: Path, lex) -> None:
    teams = _tool("builds_teams")
    team = _pool_team()
    other = copy.deepcopy(team)
    other[0]["item"] = "Leftovers" if team[0]["item"] != "Leftovers" else "Life Orb"
    store = _store(
        _records(A, team, {0: {"item": team[0]["item"]}}), _records(B, other, {0: {"item": other[0]["item"]}})
    )
    doc = teams.build_doc(store, lex, runs=tmp_path / "none")
    assert [t["stats"]["appearances"] for t in doc["teams"]] == [1, 1]
    assert doc["teams"][1]["id"] == doc["teams"][0]["id"] + "~2"


def _battle_folder(
    runs: Path,
    bid: str,
    preview: list[str],
    enters: list[str],
    *,
    number: int = 1,
    outcome: str = "unknown",
    rating: str = "1640.5",
    run_end: str | None = "loss",
    cg_end: str | None = None,
) -> Path:
    folder = runs / "20261205-100000-run" / f"battle-{number}"
    folder.mkdir(parents=True)
    (folder / "battle_id.json").write_text(json.dumps({"battle_id": bid}), encoding="utf-8")
    (folder / "battle_log.txt").write_text(
        "# Pokemon Champions battle log (Ranked Singles)\nbattle_id: " + bid + f"\nbattle_number: {number}\n"
        f"own_team: Team 4\nown_rank_before: tier=Master Ball; rank=4; placement=unknown; rating={rating}\n"
        f"own_rank_after: unknown\noutcome: {outcome}\n\n=== Turn 1 ===\n",
        encoding="utf-8",
    )
    if run_end is not None:
        (runs / "20261205-100000-run" / "events.jsonl").write_text(
            json.dumps({"event": "battle_end", "battle": number, "outcome": run_end}) + "\n", encoding="utf-8"
        )
    events = [{"k": "turn", "n": 1}]
    for n, mon in enumerate(enters, 2):
        events += [{"k": "enter", "side": "opp", "mon": mon}, {"k": "enter", "side": "own", "mon": "garchomp"},
                   {"k": "turn", "n": n}]  # fmt: skip
    rows = [{"type": "battle_start", "battle": bid, "opp_preview": preview}, {"type": "events", "events": events}]
    rows += [{"type": "battle_end", "result": cg_end}] if cg_end else []
    (folder / "cg-messages.jsonl").write_text(
        "".join(json.dumps({"dir": "sent", "message": m}) + "\n" for m in rows), encoding="utf-8"
    )
    return folder


def test_brought_and_lead_come_from_the_battles_events(tmp_path: Path, lex) -> None:
    teams, to_id = _tool("builds_teams"), _tool("builds_common").to_id
    team = _pool_team()
    preview = [to_id(b["species"]) for b in team]
    _battle_folder(tmp_path, B, preview, [preview[4], preview[1], preview[4], preview[2], preview[0]])
    doc = teams.build_doc(_store(_records(B, team)), lex, runs=tmp_path)
    b = doc["teams"][0]["battles"][0]
    assert b["brought"] == [4, 1, 2] and b["lead"] == 4  # in order of appearance, at most three
    assert (b["outcome"], b["our_team"], b["rating_before"], b["turns"]) == ("loss", "Team 4", 1640.5, 6)
    assert b["run"] == "20261205-100000-run"


def test_stats_count_a_forfeit_as_an_appearance_and_teams_carry_no_weight(tmp_path: Path, lex) -> None:
    teams = _tool("builds_teams")
    rows = [{"date": "2026-12-04", "outcome": "opponent_forfeit"}, {"date": "2026-12-05", "outcome": "loss"}]
    stats = teams.stats_of(rows)
    assert (stats["appearances"], stats["wins"], stats["losses"], stats["forfeits"]) == (2, 0, 1, 1)
    assert (stats["first"], stats["last"]) == ("2026-12-04", "2026-12-05")
    doc = teams.build_doc(_store(_records(A, _pool_team())), lex, runs=tmp_path / "none")
    assert set(doc) == {"schema", "note", "teams"}
    assert set(doc["teams"][0]) == {"id", "stats", "members", "battles", "notes"}
    assert not hasattr(teams, "team_weight")


def test_merge_keeps_only_builds_holding_every_battles_confirmed_parts() -> None:
    teams = _tool("builds_teams")
    b = _pool_team()[0]
    alt = {
        **b,
        "moves": [b["moves"][1], b["moves"][0], b["moves"][2], "Protect" if "Protect" not in b["moves"] else "Rest"],
    }
    first = {"species": b["species"], "_key": "a", "confirmed": {"moves": [b["moves"][3]]},
             "builds": [{**b, "share": 0.5}, {**alt, "share": 0.5}]}  # fmt: skip
    second = {"species": b["species"], "_key": "b", "confirmed": {"moves": [b["moves"][0]]},
              "builds": [{**b, "share": 1.0}]}  # fmt: skip
    builds, basis, notes = teams.merge_member([first, second])
    assert [x["share"] for x in builds] == [1.0] and not notes and basis == [first, second]
    assert len(teams.shown_of([first, second])["moves"]) == 2
    builds, basis, notes = teams.merge_member([first, {**second, "confirmed": {"moves": ["Splash"]}}])
    assert notes and [x["share"] for x in builds] == [1.0]  # none agrees: the latest battle's builds, said so
    assert [r["_key"] for r in basis] == ["b"]  # and only that battle's confirmed parts hold for them


def test_the_o_export_keeps_legal_alternatives_with_a_joint_choice_of_six_items(tmp_path: Path, lex) -> None:
    teams, o, export = _tool("builds_teams"), _tool("builds_teams_o"), _tool("builds_export")
    team = _pool_team()
    store = _store(_records(A, team))
    recs = store["records"]
    keys = sorted(recs, key=lambda k: recs[k]["slot"])
    first = recs[keys[0]]["builds"][0]
    recs[keys[0]]["builds"] = [{**first, "share": 0.6}, {**first, "nature": "Hardy", "share": 0.4}]
    second = recs[keys[1]]["builds"][0]
    recs[keys[1]]["builds"] = [{**second, "share": 0.7}, {**second, "item": team[2]["item"], "share": 0.3}]
    doc = teams.build_doc(store, lex, runs=tmp_path / "none")
    out, notes, touched = o.o_teams(doc, store, lex)
    assert len(out) == 1 and touched == 1 and any("Item Clause" in n for n in notes)
    members = out[0]["team"]
    assert [len(m["builds"]) for m in members] == [2, 1, 1, 1, 1, 1]  # the second's clashing item is gone
    _check_o(out, export)
    assert set(out[0]) == {"date", "source", "id", "battles", "brings", "team"}  # section O as agreed: no weight
    assert out[0]["battles"] == [{"battle": A, "date": "2026-12-04", "outcome": "unknown", "our_team": None,
                                  "rating": None}]  # fmt: skip
    assert out[0]["brings"] == [{"battle": A, "brought": [0, 1, 2], "lead": None}]  # the store's, no lead


def _check_o(out: list[dict], export) -> None:
    for t in out:
        for m in t["team"]:
            assert sum(b["share"] for b in m["builds"]) == pytest.approx(1.0, abs=1e-6)
            sets = [{k: v for k, v in b.items() if k != "share"} for b in m["builds"]]
            accepted, errors = cg.check_teams(json.dumps([[s] * 6 for s in sets]))
            assert accepted == len(sets) and not errors, (t["id"], errors)
            assert all(_tool("builds_common").agrees(b, m["confirmed"]) for b in m["builds"]), (t["id"], m["species"])
        assert export.item_clause_pick(t["team"]) is not None, t["id"]


def test_the_items_left_free_by_the_others_are_the_usable_ones() -> None:
    o = _tool("builds_teams_o")
    assert o.usable_items([{"lo"}, {"lo", "lefties"}, {"sash"}]) == [{"lo"}, {"lefties"}, {"sash"}]
    assert o.usable_items([{"lo"}, {"lo"}]) == [set(), set()]
    assert o.shares([1, 1, 1]) == pytest.approx([1 / 3] * 3, abs=1e-5) and sum(o.shares([1, 1, 1])) == pytest.approx(
        1.0
    )


def test_the_committed_files_are_current_and_the_o_file_is_legal() -> None:
    export = _tool("builds_export")
    assert export.main(["--check"]) == 0, "run: python tools/builds_export.py"
    data = repo_root() / "network" / "trainer" / "data"
    out = json.loads((data / "seen_teams_o.json").read_text(encoding="utf-8"))
    md = json.loads(_tool("builds_teams").TEAMS.read_text(encoding="utf-8"))
    _check_o(out, export)
    assert not (data / "seen_teams_weights.json").exists()  # weights are CG's decision
    assert all("weight" not in t for t in md["teams"]) and all("weight" not in t for t in out)
    assert {t["id"] for t in out} <= {t["id"] for t in md["teams"]}


def _card(bid: str, species: str, *items: str) -> dict:
    sid = _tool("builds_common").to_id(species)
    return {f"{bid}/{sid}": {"battle_id": bid, "species_id": sid, "items_ruled_out": [{"item": i} for i in items]}}


def test_an_item_ruled_out_in_one_battle_and_confirmed_in_another_splits_the_same_six(tmp_path: Path, lex) -> None:
    teams = _tool("builds_teams")
    team = _pool_team()
    store = _store(_records(A, team, {0: {"item": team[0]["item"]}}), _records(B, team))
    doc = teams.build_doc(store, lex, runs=tmp_path / "none", cards=_card(B, team[0]["species"], team[0]["item"]))
    assert [t["stats"]["appearances"] for t in doc["teams"]] == [1, 1]  # a Sitrus eaten, then none at 12%
    assert doc["teams"][1]["battles"][0]["ruled_out"] == {
        _tool("builds_common").to_id(team[0]["species"]): [team[0]["item"]]
    }
    doc = teams.build_doc(store, lex, runs=tmp_path / "none", cards=_card(B, team[0]["species"], "Toxic Orb"))
    assert [t["stats"]["appearances"] for t in doc["teams"]] == [2]  # an item nobody confirmed: one team


def test_brought_builds_outweigh_guesses_and_other_battles_rule_out_items() -> None:
    teams = _tool("builds_teams")
    b = _pool_team()[0]
    guess = {**b, "item": "Toxic Orb" if b["item"] != "Toxic Orb" else "Flame Orb"}
    seen = {"species": b["species"], "_key": "a", "brought": True, "confirmed": {}, "builds": [{**b, "share": 1.0}]}
    unseen = {
        "species": b["species"],
        "_key": "b",
        "brought": False,
        "confirmed": {},
        "builds": [{**guess, "share": 1.0}],
    }
    builds, _, notes = teams.merge_member([seen, unseen])
    assert [x["item"] for x in builds] == [b["item"]] and not notes  # the unbrought battle's guess is left out
    both = {**unseen, "brought": True, "builds": [{**guess, "share": 0.5}, {**b, "share": 0.5}]}
    builds, _, _ = teams.merge_member([seen, both], [set(), {_tool("builds_common").to_id(b["item"])}])
    # the second battle ruled out the first's item: only its own builds survive, its own card is its reviewer's
    assert sorted(x["item"] for x in builds) == sorted([guess["item"], b["item"]])
    assert [x["share"] for x in builds if x["item"] == b["item"]] == pytest.approx([0.5])


def test_cgs_forfeit_is_the_opponents_and_an_unknown_outcome_comes_from_our_rating(tmp_path: Path, lex) -> None:
    teams, battles = _tool("builds_teams"), _tool("builds_teams_battles")
    team = _pool_team()
    preview = [_tool("builds_common").to_id(x["species"]) for x in team]
    _battle_folder(tmp_path, A, preview, preview[:3], run_end=None, cg_end="forfeit")
    doc = teams.build_doc(_store(_records(A, team)), lex, runs=tmp_path)
    t = doc["teams"][0]
    assert (t["battles"][0]["outcome"], t["battles"][0]["outcome_source"]) == ("opponent_forfeit", "cg")
    assert (t["stats"]["appearances"], t["stats"]["losses"], t["stats"]["forfeits"]) == (1, 0, 1)
    runs = tmp_path / "rating"
    first = _battle_folder(runs, A, preview, preview[:3], rating="1472.927", run_end="unknown", cg_end="unknown")
    assert battles.outcome_of(battles.log_header(first), first, []) == ("unknown", None)  # no next battle yet
    _battle_folder(runs, B, preview, preview[:3], number=2, rating="1492.817")
    assert battles.outcome_of(battles.log_header(first), first, []) == ("win", "rating")


def test_the_o_confirmed_parts_are_in_every_alternative_after_a_fallback(tmp_path: Path, lex) -> None:
    teams, o, export = _tool("builds_teams"), _tool("builds_teams_o"), _tool("builds_export")
    team = _pool_team()
    first = team[0]
    extra = next(m for m in ("Protect", "Substitute", "Rest") if m not in first["moves"])
    other = {**first, "moves": [extra, *first["moves"][1:]]}  # lacks the move the first battle confirmed
    store = _store(_records(A, team, {0: {"moves": [first["moves"][0]]}}), _records(B, team, {0: {"moves": [extra]}}))
    store["records"][f"{B}/{_tool('builds_common').to_id(first['species'])}"]["builds"] = [
        {**other, "share": 1.0, "source": {}, "reason": "test"}
    ]
    doc = teams.build_doc(store, lex, runs=tmp_path / "none")
    assert len(doc["teams"]) == 1 and doc["teams"][0]["notes"]  # no build holds both: the latest battle's
    out, _, _ = o.o_teams(doc, store, lex)
    member = out[0]["team"][0]
    assert member["confirmed"]["moves"] == [extra] and len(member["builds"]) == 1
    _check_o(out, export)

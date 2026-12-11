"""The builds sweep's tools (tools/builds_store.py, builds_export.py, builds_speed.py): the store refuses a reviewed
build that is incomplete, over the stat-point caps, illegal, without the confirmed parts or with shares that do not
sum to 1; the lookahead builds file keeps a sighting at five pool sets however its shares split; a ladder team is a
dated team object Champions Gym reads; the committed generated files are what the export writes. Skipped when
champions_gym (the installed wheel) is not importable."""

from __future__ import annotations

import copy
import importlib
import json
import sys
from pathlib import Path

import pytest

cg = pytest.importorskip("champions_gym")

from pcsa.common.paths import repo_root  # noqa: E402

STATS = ("hp", "atk", "def", "spa", "spd", "spe")
BID = "20261205T121803-1fdfa880"


def _tool(name: str):
    """A module of tools/ (they import one another by name, from that folder)."""
    tools = str(repo_root() / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    return importlib.import_module(name)


def _pool_team() -> list[dict]:
    """The first team of CG's shipped pool whose six sets are complete, as builds."""
    common = _tool("builds_common")
    teams = (common.members(t) for t in common.pool_teams())  # plain lists or dated objects (CG 0.9.0.dev11)
    team = next(t for t in teams if all(len(s["moves"]) == 4 for s in t))
    return [common.from_teams_set(s) for s in team]


def _record(build: dict, slot: int = 0, confirmed_moves: tuple = (), item: str | None = None) -> dict:
    confirmed = {"moves": list(confirmed_moves), "item": item, "item_how": "shown" if item else None, "ability": None,
                 "mega": None, "speed": {"min_speed": None, "max_speed": None}}  # fmt: skip
    source = dict.fromkeys(("moves", "item", "ability", "nature", "points"), "pool")
    return {"battle_id": BID, "date": "2026-12-05", "slot": slot, "species": build["species"], "brought": True,
            "confirmed": confirmed, "builds": [{"share": 1.0, **build, "source": source, "reason": "test"}],
            "reviewed_by": None, "updated": "2026-12-05"}  # fmt: skip


def _store(tmp_path: Path, records: dict) -> Path:
    path = tmp_path / "builds_md.json"
    path.write_text(json.dumps({"schema": "pcsa-builds-md/1", "records": records}), encoding="utf-8")
    return path


def test_merge_takes_a_valid_review_and_refuses_each_bad_one_with_its_reason(tmp_path: Path, capsys) -> None:
    tool = _tool("builds_store")
    build = _pool_team()[0]
    key = f"{BID}/{tool.to_id(build['species'])}"
    store = _store(tmp_path, {key: _record(build, confirmed_moves=(build["moves"][0],), item=build["item"])})
    good = copy.deepcopy(_record(build))["builds"][0]
    other = {**good, "nature": "Hardy" if build["nature"] != "Hardy" else "Bashful"}
    bad = {
        "three moves": [{**good, "moves": good["moves"][:3]}],
        "points over 32": [{**good, "points": {**good["points"], "hp": 33}}],
        "points over 66": [{**good, "points": dict.fromkeys(STATS, 12)}],
        "a move it cannot learn": [{**good, "moves": [good["moves"][0], "Spore", *good["moves"][2:]]}],
        "without the confirmed move": [{**good, "moves": ["Protect", *good["moves"][1:]]}],
        "without the confirmed item": [{**good, "item": "Choice Scarf" if good["item"] != "Choice Scarf" else "Leftovers"}],
        "shares of 0.9": [{**good, "share": 0.5}, {**other, "share": 0.4}],
    }  # fmt: skip
    for why, builds in bad.items():
        reviewed = tmp_path / "bad.json"
        reviewed.write_text(
            json.dumps({"records": {key: {"builds": builds, "reviewed_by": "test"}}}), encoding="utf-8"
        )
        assert tool.main(["--store", str(store), "merge", str(reviewed)]) == 1, why
        assert "refused" in capsys.readouterr().out, why
    assert json.loads(store.read_text(encoding="utf-8"))["records"][key]["reviewed_by"] is None
    reviewed = tmp_path / "good.json"
    split = [{**good, "share": 0.4}, {**other, "share": 0.6}]
    reviewed.write_text(json.dumps({"records": {key: {"builds": split, "reviewed_by": "test"}}}), encoding="utf-8")
    assert tool.main(["--store", str(store), "merge", str(reviewed)]) == 0
    rec = json.loads(store.read_text(encoding="utf-8"))["records"][key]
    assert rec["reviewed_by"] == "test" and [b["share"] for b in rec["builds"]] == [0.6, 0.4]
    assert rec["confirmed"]["moves"] == [build["moves"][0]]


def test_a_sighting_weighs_five_pool_sets_however_its_shares_split() -> None:
    common, export = _tool("builds_common"), _tool("builds_export")
    assert export.apportion([0.6, 0.4]) == [30, 20]
    assert sum(export.apportion([1 / 3] * 3)) == export.PER_SIGHTING == 5 * export.POOL_SCALE
    build = _pool_team()[0]
    other = {**build, "nature": "Hardy" if build["nature"] != "Hardy" else "Bashful"}
    record = _record(build)
    record["builds"] = [{**record["builds"][0], "share": 0.6}, {**record["builds"][0], **other, "share": 0.4}]
    pool = [[common.to_teams_set(build)] * 6]
    table, dropped = export.lookahead_table(pool, {"records": {f"{BID}/x": record}}, {"species": {}}, common.Lex())
    assert not dropped
    rows = {(r["nature"], tuple(r.get("dates", ()))): r["count"] for r in table[build["species"]]}
    assert rows == {(build["nature"], ()): 6 * export.POOL_SCALE, (build["nature"], ("2026-12-05",)): 30,
                    (other["nature"], ("2026-12-05",)): 20}  # fmt: skip


def test_an_opgg_pool_team_weighs_three_plain_pool_teams_below_a_sighting() -> None:
    """The owner's order (7 Dec 2026): live sightings first, op.gg second, CG's original pool last."""
    common, export = _tool("builds_common"), _tool("builds_export")
    build = _pool_team()[0]
    team = [common.to_teams_set(build)] * 6
    opgg = {"date": "2026-12-06", "source": "opgg", "weight": 3, "team": team}
    plain, _ = export.lookahead_table([team], {"records": {}}, {"species": {}}, common.Lex())
    both, _ = export.lookahead_table([team, opgg], {"records": {}}, {"species": {}}, common.Lex())
    count = lambda table: sum(r["count"] for r in table[build["species"]])  # noqa: E731
    assert count(plain) == 6 * export.POOL_SCALE and count(both) == 6 * export.POOL_SCALE * (1 + export.OPGG_WEIGHT)
    assert export.POOL_SCALE < export.OPGG_WEIGHT * export.POOL_SCALE < export.PER_SIGHTING
    assert export.pool_weight({"source": "pcsa-ladder", "team": team}) == 1


def test_a_member_never_brought_is_no_sighting() -> None:
    common, export = _tool("builds_common"), _tool("builds_export")
    build = _pool_team()[0]
    record = {**_record(build), "brought": False}
    table, _ = export.lookahead_table([], {"records": {f"{BID}/x": record}}, {"species": {}}, common.Lex())
    assert build["species"] not in table


def test_a_ladder_team_already_in_cgs_pool_is_counted_once(monkeypatch) -> None:
    """CG's pool holds the ladder teams pcsa handed over: dated objects with the battle id from 0.9.0.dev11, one
    object per team (its id the six species) from 0.9.0.dev15. The store already counts every one of them."""
    export = _tool("builds_export")
    team = _pool_team()
    ours = {"date": "2026-12-05", "source": "pcsa-ladder", "id": BID, "team": team}
    by_team = {"date": "2026-12-05", "source": "pcsa-ladder", "id": "a-b-c-d-e-f", "team": team}
    opgg = {"date": "2026-12-07", "source": "opgg", "id": "opgg-1", "weight": 3, "team": team}
    monkeypatch.setattr(export, "pool_teams", lambda: [team, ours, by_team, opgg])
    assert export.cg_pool({"records": {f"{BID}/x": _record(team[0])}}) == [team, opgg]


def test_a_team_takes_the_alternatives_that_keep_its_items_apart() -> None:
    """CG's check of the first export (5 Dec): 37 teams held one item twice. The team now takes, among each
    member's builds, the choice with the most share whose items all differ, and is left out when none does."""
    export = _tool("builds_export")

    def rec(*items_shares: tuple[str, float]) -> dict:
        return {"builds": [{"item": item, "share": share} for item, share in items_shares]}

    recs = [rec(("Focus Sash", 0.7), ("Leftovers", 0.3)), rec(("Focus Sash", 0.6), ("Choice Scarf", 0.4))]
    assert export.item_clause_pick(recs) == [0, 1]  # 0.7 + 0.4 beats 0.3 + 0.6
    assert export.item_clause_pick([rec(("Leftovers", 1.0)), rec(("Leftovers", 1.0))]) is None


def test_a_ladder_team_is_a_dated_team_object_champions_gym_reads(tmp_path: Path) -> None:
    common, export = _tool("builds_common"), _tool("builds_export")
    team = _pool_team()
    records = {f"{BID}/{common.to_id(b['species'])}": _record(b, slot=i) for i, b in enumerate(team)}
    teams, left = export.ladder_teams({"records": records}, common.Lex())
    assert not left and len(teams) == 1
    obj = teams[0]
    assert (obj["date"], obj["source"], obj["id"]) == ("2026-12-05", "pcsa-ladder", BID)
    assert [s["species"] for s in obj["team"]] == [b["species"] for b in team]
    accepted, errors, dates = cg.check_teams(json.dumps([obj]), dates=True)
    assert (accepted, errors, dates["dated"], dates["first"]) == (1, [], 1, "2026-12-05")
    path = tmp_path / "teams.json"
    path.write_text(json.dumps(common.pool_teams()[:3] + teams), encoding="utf-8")
    env = cg.BatchEnv(str(path), 2, seed=1)
    assert env.team_count == 4 and "2026-12-05" in env.team_dates


def test_a_turn_order_bounds_their_speed() -> None:
    speed = _tool("builds_speed")
    from pcsa.network.builds import Dex

    dex = Dex.load()
    own = [{"species": "garchomp", "item": "lifeorb", "ability": "roughskin", "nature": "jolly",
            "points": {"spe": 32}, "stats": {"spe": 154}}]  # fmt: skip
    tr = speed.CardTracker(dex, own=own)
    tr.feed([{"k": "turn", "n": 1}, {"k": "enter", "side": "own", "mon": "garchomp"},
             {"k": "enter", "side": "opp", "mon": "dragapult"},
             {"k": "move", "side": "opp", "mon": "dragapult", "move": "dracometeor"},
             {"k": "move", "side": "own", "mon": "garchomp", "move": "earthquake"}])  # fmt: skip
    tr.finish()
    assert [(f["turn"], f["our_speed"], f["they_moved_first"], f["usable"]) for f in tr.facts] == [
        (1, 154, True, True)
    ]
    bounds = speed.speed_bounds(tr.facts, dex, "dragapult", None, None)
    assert bounds["min_speed"] >= 154 and bounds["max_speed"] is None
    assert (
        bounds["points_by_nature"]["-spe"] is not None
    )  # base 142: a Speed-lowering nature with enough points still outspeeds 154


def test_the_generated_files_are_what_the_export_writes() -> None:
    assert _tool("builds_export").main(["--check"]) == 0, "run: python tools/builds_export.py"

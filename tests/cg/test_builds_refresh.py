"""The builds store kept in step with its evidence cards (tools/builds_store.py refresh / conflicts, written in
tools/builds_refresh.py): refresh rebuilds the confirmed parts (Mega, ruled-out items, usable speed bounds, Illusion)
and brought from the current card and keeps the builds; conflicts lists the builds that now contradict them; merge
refuses a build holding a ruled-out item or lacking a confirmed Mega's stone. Skipped when champions_gym (the
installed wheel) is not importable."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

pytest.importorskip("champions_gym")

from tests.cg.test_builds_sweep import BID, _record, _store, _tool  # noqa: E402


def _pool_build(species: str, stone: bool) -> dict:
    """CG's most common pool build of `species` with (or without) a Mega stone."""
    common = _tool("builds_common")
    pairs = common.ranked(common.pool_builds()[common.to_id(species)])
    return next(b for b, _ in pairs if common.to_id(b["item"]).endswith(("ite", "itex", "itey", "itez")) == stone)


def _card(rec: dict, **over) -> dict:
    """A card for a store record: nothing revealed, no speed fact, no world build, unless given."""
    card = {"battle_id": rec["battle_id"], "brought": rec["brought"], "illusion": None, "items_ruled_out": [],
            "revealed": {"moves": [], "item": None, "item_how": None, "ability": None, "mega": None},
            "speed": {"facts": [], "bounds": {"facts_used": 0, "min_speed": None, "max_speed": None}},
            "world_builds": {"in_worlds": 0.0, "builds": []}}  # fmt: skip
    return {**card, **over}


def _cards(tmp_path: Path, cards: dict) -> Path:
    folder = tmp_path / "cards"
    folder.mkdir(exist_ok=True)
    (folder / "cards-2026-12-05.json").write_text(json.dumps({"cards": cards}), encoding="utf-8")
    return folder


def test_refresh_rebuilds_the_confirmed_parts_from_the_card_and_keeps_the_builds(tmp_path: Path) -> None:
    store_tool = _tool("builds_store")
    build = _pool_build("Golisopod", stone=True)
    key = f"{BID}/golisopod"
    old = _record(build)
    store = _store(tmp_path, {key: old})
    fact = {"turn": 1, "they_moved_first": True, "usable": False, "caveats": ["priority"]}
    card = _card(old, brought=False, illusion={"was_disguise_of": ["Zoroark-Hisui"], "brought_itself": False},
                 revealed={"moves": [build["moves"][0]], "item": build["item"], "item_how": "mega stone",
                           "ability": None, "mega": "Golisopod-Mega"},
                 items_ruled_out=[{"item": "Life Orb", "turn": 2, "why": "lost no HP"},
                                  {"item": "Life Orb", "turn": 3, "why": "lost no HP"}],
                 speed={"facts": [fact], "bounds": {"min_speed": 120, "max_speed": None}})  # fmt: skip
    assert store_tool.main(["--store", str(store), "refresh", "--cards", str(_cards(tmp_path, {key: card}))]) == 0
    rec = json.loads(store.read_text(encoding="utf-8"))["records"][key]
    assert rec["brought"] is False and rec["builds"] == old["builds"]
    assert rec["confirmed"] == {"moves": [build["moves"][0]], "item": build["item"], "item_how": "mega stone",
                                "ability": None, "mega": "Golisopod-Mega",
                                "speed": {"min_speed": None, "max_speed": None},  # only unusable facts: no bounds
                                "ruled_out": ["Life Orb"], "illusion": card["illusion"]}  # fmt: skip


def test_conflicts_lists_each_kind_and_the_no_evidence_species(tmp_path: Path) -> None:
    store_tool, common = _tool("builds_store"), _tool("builds_common")
    plain = _pool_build("Golisopod", stone=False)
    records = {
        "mega": _record({**plain, "item": "Rocky Helmet"}, slot=0),
        "ruled": _record({**plain, "item": "Life Orb"}, slot=1),
        "void": _record({**plain, "item": "Sitrus Berry"}, slot=2),
        "nostone": _record({**plain, "item": "Shell Bell"}, slot=3),
        "clause1": _record({**plain, "item": "Leftovers"}, slot=4),
        "clause2": _record({**plain, "item": "Leftovers"}, slot=5),
    }
    records["mega"]["confirmed"]["mega"] = "Golisopod-Mega"  # logged without its stone
    records["ruled"]["confirmed"]["ruled_out"] = ["Life Orb"]
    records["void"]["builds"][0]["reason"] = "non-Mega: Garchomp Mega Evolved"
    records["void"]["confirmed"]["item"] = records["void"]["builds"][0]["item"]  # not no_stone, only void
    records["ruled"]["confirmed"]["speed"]["max_speed"] = 1
    records["clause2"]["brought"] = False
    for name in ("ruled", "mega", "clause1", "clause2"):
        records[name]["builds"][0]["reason"] = "a teammate's Mega does not rule out a stone"
    store = {"schema": "pcsa-builds-md/1", "records": {f"{BID}/{k}": r for k, r in records.items()}}
    cards = {k: _card(r) for k, r in store["records"].items()}
    cards[f"{BID}/clause1"]["revealed"]["moves"] = [plain["moves"][0]]
    out = _tool("builds_refresh").find_conflicts(store, cards, common.Lex(), store_tool.Dex.load())
    kinds = {k.split("/")[1]: e["kinds"] for k, e in out["records"].items()}
    assert kinds["mega"] == ["missing_confirmed"]
    assert "Golisopite" in out["records"][f"{BID}/mega"]["conflicts"][0]["what"]
    assert kinds["ruled"] == ["no_stone_despite_data", "ruled_out_item", "speed"]
    assert kinds["void"] == ["void_mega_reason"]
    assert "no_stone_despite_data" in kinds["nostone"]
    assert "item_clause" in kinds["clause1"] and "item_clause" in kinds["clause2"]
    assert out["item_clause_battles"][BID]["sets"] == [[f"{BID}/clause1", f"{BID}/clause2"]]
    assert out["no_evidence"]["Golisopod"]["keys"] == [f"{BID}/clause2", f"{BID}/mega", f"{BID}/nostone",
                                                         f"{BID}/ruled", f"{BID}/void"]  # fmt: skip


def test_a_reason_stating_the_mega_rule_rightly_is_no_conflict() -> None:
    clauses = _tool("builds_refresh").void_mega_clauses
    assert clauses("pool set; a teammate's Mega Evolution does not rule out a stone") == []
    assert clauses("non-mega pool set; led without Mega Evolving, which favours a non-stone item") == []
    assert clauses("Charizard is the team mega; world moves") == ["Charizard is the team mega"]
    assert clauses("Golisopod takes the Mega slot.") == ["Golisopod takes the Mega slot."]
    assert clauses("only one Mega per team") == ["only one Mega per team"]


def test_merge_refuses_a_ruled_out_item_and_a_build_without_its_megas_stone(tmp_path: Path, capsys) -> None:
    tool = _tool("builds_store")
    key = f"{BID}/golisopod"
    rec = _record(_pool_build("Golisopod", stone=True))
    rec["confirmed"] = {**rec["confirmed"], "mega": "Golisopod-Mega", "ruled_out": ["Life Orb"]}
    store = _store(tmp_path, {key: rec})
    good = copy.deepcopy(rec["builds"][0])
    reviewed = tmp_path / "reviewed.json"
    for why, build, says in (("without the stone", {**good, "item": "Leftovers"}, "needs Golisopite"),
                             ("ruled out", {**good, "item": "Life Orb"}, "ruled it out")):  # fmt: skip
        reviewed.write_text(json.dumps({"records": {key: {"builds": [build], "reviewed_by": "t"}}}), encoding="utf-8")
        assert tool.main(["--store", str(store), "merge", str(reviewed)]) == 1, why
        assert says in capsys.readouterr().out, why
    reviewed.write_text(json.dumps({"records": {key: {"builds": [good], "reviewed_by": "t"}}}), encoding="utf-8")
    assert tool.main(["--store", str(store), "merge", str(reviewed)]) == 0

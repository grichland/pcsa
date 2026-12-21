"""Re-iteming the store by what nobody saw (tools/builds_reapply.py, `builds_store.py reitem`)."""

from __future__ import annotations

import json
from collections import Counter

import pytest

pytest.importorskip("champions_gym")
from tests.cg.test_builds_sweep import _tool  # noqa: E402


def test_a_value_our_battles_showed_often_is_never_implausible() -> None:
    re = _tool("builds_reapply")
    shown = Counter({"weaknesspolicy": 16, "dragoninite": 33, "rockyhelmet": 9})
    target = {"weaknesspolicy": 0.02, "choiceband": 0.02, "expertbelt": 0.15, "lifeorb": 0.25}
    assert not re.implausible("weaknesspolicy", "world", shown, target)  # 28% of the reveals, whatever the target says
    assert re.implausible("choiceband", "ladder", shown, target)  # under 10% of both
    assert re.implausible("expertbelt", "world", shown, target)  # a world's item no battle showed, target under 20%
    assert not re.implausible("expertbelt", "ladder", shown, target)  # our own sighting's item at 15% stands
    assert not re.implausible("lifeorb", "authored", shown, target)  # never shown but a fifth of the target
    assert not re.implausible("shucaberry", "world", Counter({"shucaberry": 1}), {})  # seen, on too few reveals


def test_units_are_spread_toward_the_split_and_confirmed_items_count() -> None:
    re = _tool("builds_reapply")
    units = [(f"u{i}", 1.0, "blackglasses") for i in range(6)] + [("u6", 1.0, "sitrusberry"), ("u7", 1.0, "leftovers")]
    picked = re.allocate(units, {"sitrusberry": 2.0}, {"sitrusberry": 0.5, "leftovers": 0.5},
                         fits=lambda uid, item: not (uid == "u0" and item == "leftovers"), movable=lambda uid, item: True)  # fmt: skip
    held = Counter(picked.values()) + Counter({"sitrusberry": 2})
    assert held == Counter({"sitrusberry": 5, "leftovers": 5})  # the two confirmed Sitrus Berry count toward the half
    assert picked["u0"] == "sitrusberry" and picked["u6"] == "sitrusberry" and picked["u7"] == "leftovers"


def test_an_unmovable_unit_stays_and_a_full_quota_is_not_overfilled() -> None:
    re = _tool("builds_reapply")
    units = [("a", 1.0, "choicescarf"), ("b", 1.0, "choicescarf"), ("c", 1.0, "widelens"), ("d", 1.0, "widelens")]
    picked = re.allocate(units, {}, {"choicescarf": 0.75, "focussash": 0.25},
                         fits=lambda uid, item: True, movable=lambda uid, item: uid != "d")  # fmt: skip
    assert picked == {"a": "choicescarf", "b": "choicescarf", "c": "choicescarf", "d": "widelens"}


def test_a_unit_that_fits_no_open_item_keeps_its_own_unless_it_is_outside_the_target() -> None:
    re = _tool("builds_reapply")
    units = [("status", 1.0, "miracleseed"), ("plain", 1.0, "miracleseed")]
    picked = re.allocate(units, {}, {"choiceband": 0.5, "lifeorb": 0.5},
                         fits=lambda uid, item: not (uid == "status" and item == "choiceband"),
                         movable=lambda uid, item: True)  # fmt: skip
    assert picked == {"status": "lifeorb", "plain": "choiceband"}
    # Choice Band alone, and the status-move unit cannot hold it: allocate leaves it (reapply gives it the fallback)
    only_band = re.allocate(units, {}, {"choiceband": 1.0}, fits=lambda uid, item: uid == "plain",
                            movable=lambda uid, item: True)  # fmt: skip
    assert only_band == {"status": "miracleseed", "plain": "choiceband"}
    # every quota full: a unit whose own item is outside the target still moves, to the item least over its quota
    full = re.allocate([("a", 1.0, "sitrusberry"), ("b", 1.0, "blackglasses")], {"leftovers": 1.0},
                       {"sitrusberry": 0.5, "leftovers": 0.5}, fits=lambda uid, item: item != "leftovers",
                       movable=lambda uid, item: True)  # fmt: skip
    assert full == {"a": "sitrusberry", "b": "sitrusberry"}


def test_a_species_follows_its_reveals_only_with_enough_of_them() -> None:
    re = _tool("builds_reapply")
    said = {"follow": "recent reveals", "start": {"Sitrus Berry": 0.45, "Red Card": 0.35, "other": 0.2}}
    assert re.follow_window(said) == 7 and re.follow_window({"follow": "reveals of the last 4 days of data"}) == 4
    assert re.follow_window({"follow": "reveals"}) == 0 and re.follow_window({"shares": {}}) is None
    assert re.followed(said, Counter({"sitrusberry": 9, "redcard": 5})) is None  # 14 reveals: the start stands
    split = re.followed(said, Counter({"sitrusberry": 12, "redcard": 8}))
    assert split == {"sitrusberry": pytest.approx(0.48), "redcard": pytest.approx(0.32), "other": 0.2}
    assert re.followed({"shares": {"Choice Band": 1.0}}, Counter({"lifeorb": 40})) is None  # follows nothing
    recs = {
        "a": {"species": "Archaludon", "brought": True, "date": "2026-12-18", "confirmed": {"item": "Sitrus Berry"}},
        "b": {"species": "Archaludon", "brought": True, "date": "2026-12-12", "confirmed": {"item": "Red Card"}},
        "c": {"species": "Archaludon", "brought": True, "date": "2026-12-11", "confirmed": {"item": "Red Card"}},
        "d": {"species": "Archaludon", "brought": False, "date": "2026-12-18", "confirmed": {"item": None}},
    }
    assert re.recent_reveals(recs)["archaludon"] == Counter({"sitrusberry": 1, "redcard": 1})  # 12-18 Dec
    assert re.recent_reveals(recs, 4)["archaludon"] == Counter({"sitrusberry": 1})  # 15-18 Dec
    assert re.recent_reveals(recs, 0)["archaludon"] == Counter({"sitrusberry": 1, "redcard": 2})  # all of them


def test_all_reveals_are_followed_with_the_owners_plus_items_capped() -> None:
    re = _tool("builds_reapply")
    shown = Counter({"rockyhelmet": 3, "sitrusberry": 1})
    said = {"follow": "reveals", "plus": ["Choice Scarf", "Choice Specs"]}
    split = re.followed(said, shown, {"choicescarf": 0.30, "choicespecs": 0.06, "rockyhelmet": 0.2})
    assert split["choicescarf"] == pytest.approx(0.15) and split["choicespecs"] == pytest.approx(0.06)  # as now, capped
    assert split["rockyhelmet"] == pytest.approx(0.79 * 0.75) and split["sitrusberry"] == pytest.approx(0.79 * 0.25)
    only = re.followed({"follow": "reveals", "only": ["Leftovers", "Rocky Helmet"], "plus": ["Assault Vest"]},
                       Counter({"leftovers": 37, "rockyhelmet": 12, "sitrusberry": 2}), {"assaultvest": 0.04})  # fmt: skip
    assert "sitrusberry" not in only and only["assaultvest"] == pytest.approx(0.04)
    assert only["leftovers"] == pytest.approx(0.96 * 37 / 49)
    assert re.followed({"follow": "reveals"}, Counter()) is None  # nothing shown: nothing to follow


def test_reitem_writes_the_store_only_with_apply(tmp_path, monkeypatch, capsys) -> None:
    store_tool, re, common = _tool("builds_store"), _tool("builds_reapply"), _tool("builds_common")
    rec = {"battle_id": "b", "date": "2026-12-18", "slot": 0, "species": "Rillaboom", "brought": False,
           "confirmed": {"moves": [], "item": None, "ability": None}, "reviewed_by": "x", "updated": "2026-12-18",
           "builds": [{"share": 1.0, "item": "Miracle Seed"}]}  # fmt: skip
    path = tmp_path / "store.json"
    path.write_text(json.dumps({"schema": common.STORE_SCHEMA, "records": {"b/rillaboom": rec}}), encoding="utf-8")
    dist = tmp_path / "distributions.json"
    dist.write_text(json.dumps({"species": {}}), encoding="utf-8")
    before = path.read_bytes()
    change = {"key": "b/rillaboom", "species": "Rillaboom", "rule": "owner", "part": "item", "old": "Miracle Seed",
              "new": "Choice Band", "share": 1.0, "top": True, "date": "2026-12-18"}  # fmt: skip
    monkeypatch.setattr(re, "reapply", lambda *a, **k: ({"b/rillaboom": [{"share": 1.0, "item": "Choice Band"}]}, [change]))
    for name in ("Lex", "load_cards"):
        monkeypatch.setattr(store_tool, name, lambda *a, **k: {})
    monkeypatch.setattr(store_tool.Dex, "load", classmethod(lambda cls: None))
    args = ["--store", str(path), "reitem", "--cards", str(tmp_path), "--distributions", str(dist)]
    assert store_tool.main([*args, "--dry-run"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert store_tool.main(args) == 0  # no --apply: a dry run too
    assert out["records_changed"] == 1 and out["applied"] is False and path.read_bytes() == before
    with pytest.raises(SystemExit):
        store_tool.main([*args, "--dry-run", "--apply"])
    assert path.read_bytes() == before
    assert store_tool.main([*args, "--apply"]) == 0
    assert json.loads(path.read_text(encoding="utf-8"))["records"]["b/rillaboom"]["builds"][0]["item"] == "Choice Band"


PTS = {"hp": 2, "atk": 32, "def": 0, "spa": 0, "spd": 0, "spe": 32}
NOTHING = {"moves": [], "item": None, "item_how": None, "ability": None, "mega": None,
           "speed": {"min_speed": None, "max_speed": None}, "ruled_out": [], "illusion": None}  # fmt: skip


def _rec(species: str, n: int, item: str, moves: list[str], ability: str, shown=(), **confirmed) -> tuple[str, dict]:
    build = {"share": 1.0, "species": species, "item": item, "ability": ability, "nature": "Jolly", "points": PTS,
             "moves": moves, "level": 50, "source": dict.fromkeys(("moves", "item", "ability", "nature", "points"), "world"),
             "reason": "a guess"}  # fmt: skip
    key = f"b{n}/{species.lower()}"
    return key, {"battle_id": f"b{n}", "date": "2026-12-18", "slot": 0, "species": species, "brought": False,
                 "confirmed": {**NOTHING, "moves": list(shown), **confirmed}, "builds": [build], "reviewed_by": "x"}  # fmt: skip


def test_shown_status_moves_stay_guessed_ones_give_way_and_a_blocked_split_takes_the_fallback(monkeypatch) -> None:
    re, common = _tool("builds_reapply"), _tool("builds_common")
    from pcsa.network.builds import Dex

    splits = {"basculegion": {"shares": {"Choice Scarf": 0.75, "Focus Sash": 0.25}, "status_move_item": "Focus Sash"},
              "rillaboom": {"shares": {"Choice Band": 1.0}, "fallback": ["Assault Vest"]}}  # fmt: skip
    monkeypatch.setattr(re.builds_dist, "owner_item_shares", lambda: splits)
    attack = ["Wave Crash", "Aqua Jet", "Flip Turn", "Last Respects"]
    agility = ["Agility", "Wave Crash", "Flip Turn", "Last Respects"]
    glide = ["Drum Beating", "U-turn", "Grassy Glide", "High Horsepower"]
    recs = dict([
        _rec("Basculegion", 1, "Choice Scarf", attack, "Adaptability"),
        _rec("Basculegion", 2, "Choice Scarf", agility, "Adaptability", shown=["Agility"]),  # Agility was shown
        _rec("Basculegion", 9, "Choice Scarf", agility, "Adaptability"),  # a guessed Scarf beside a guessed Agility
        _rec("Basculegion", 3, "Mystic Water", attack, "Adaptability"),
        _rec("Basculegion", 4, "Mystic Water", attack, "Adaptability"),
        _rec("Basculegion", 5, "Mystic Water", attack, "Adaptability"),
        _rec("Rillaboom", 6, "Miracle Seed", glide, "Grassy Surge"),
        _rec("Rillaboom", 7, "Miracle Seed", glide, "Grassy Surge"),  # a teammate showed Choice Band
        _rec("Rillaboom", 8, "Miracle Seed", glide, "Grassy Surge", ruled_out=["Choice Band", "Assault Vest"]),
    ])  # fmt: skip
    cards = {"b7/rillaboom": {"team": {"confirmed_items": {"Garchomp": {"item": "Choice Band", "how": "shown"}}}}}

    def entry(species: str, ability: str, moves: list[str], items: dict[str, float]) -> dict:
        builds = [{**_rec(species, 0, item, moves, ability)[1]["builds"][0], "share": share} for item, share in items.items()]
        return {"builds": builds, "data_items": {"pool": items}, "observed": {}}

    dist = {"Basculegion": entry("Basculegion", "Adaptability", attack, {"Choice Scarf": 0.6, "Focus Sash": 0.2, "Mystic Water": 0.2}),
            "Rillaboom": entry("Rillaboom", "Grassy Surge", glide, {"Choice Band": 0.4, "Life Orb": 0.3, "Miracle Seed": 0.2, "Assault Vest": 0.1})}  # fmt: skip
    new, changes = re.reapply(recs, cards, dist, common.Lex(), Dex.load())
    held = {key: (new[key] if key in new else recs[key]["builds"])[0] for key in recs}
    moved = [c for c in changes if c["part"] == "move"]
    assert [(c["key"], c["rule"], c["old"], c["new"]) for c in moved] == [("b9/basculegion", "guessed-status", "Agility", "Aqua Jet")]
    assert held["b2/basculegion"]["item"] == "Focus Sash" and held["b2/basculegion"]["moves"] == agility  # shown: real
    assert held["b9/basculegion"]["item"] == "Choice Scarf"  # the guessed Agility gave way to the owner's split
    assert held["b9/basculegion"]["moves"] == ["Aqua Jet", "Wave Crash", "Flip Turn", "Last Respects"]
    plain = Counter(held[f"b{n}/basculegion"]["item"] for n in (1, 3, 4, 5, 9))
    assert plain == Counter({"Choice Scarf": 4, "Focus Sash": 1})  # 75/25 over the five that showed no status move
    assert held["b6/rillaboom"]["item"] == "Choice Band"
    assert held["b7/rillaboom"]["item"] == "Assault Vest"  # the owner's fallback
    assert held["b8/rillaboom"]["item"] == "Life Orb"  # the fallback ruled out too: the heaviest plausible other
    rules = {c["key"]: c["rule"] for c in changes}
    assert rules["b2/basculegion"] == "status" and rules["b7/rillaboom"] == "fallback" and rules["b8/rillaboom"] == "fallback"
    outside = {r["key"]: r["reason"] for r in re.RESIDUAL}
    assert set(outside) == {"b7/rillaboom", "b8/rillaboom"}  # Focus Sash is a split item: b2 is not outside it
    assert outside["b7/rillaboom"] == "fallback: a teammate holds it"


def test_a_species_the_owner_only_confirmed_is_left_alone_when_the_rules_would_move_it(monkeypatch) -> None:
    re, common = _tool("builds_reapply"), _tool("builds_common")
    from pcsa.network.builds import Dex

    quake = ["Earthquake", "Extreme Speed", "Fire Punch", "Ice Spinner"]
    recs = dict([_rec("Dragonite", n, "Expert Belt", quake, "Multiscale") for n in range(1, 4)]
                + [_rec("Dragonite", n, "Weakness Policy", quake, "Multiscale") for n in range(4, 8)])  # fmt: skip
    items = {"Weakness Policy": 0.6, "Rocky Helmet": 0.35, "Expert Belt": 0.05}
    builds = [{**_rec("Dragonite", 0, item, quake, "Multiscale")[1]["builds"][0], "share": share} for item, share in items.items()]
    dist = {"Dragonite": {"builds": builds, "data_items": {"pool": items}, "observed": {}}}
    monkeypatch.setattr(re.builds_dist, "owner_item_shares", lambda: {})
    _, changes = re.reapply(recs, {}, dist, common.Lex(), Dex.load())
    assert {c["old"] for c in changes} == {"Expert Belt"}  # the general rule: a world's item no battle showed
    monkeypatch.setattr(re.builds_dist, "owner_item_shares", lambda: {"dragonite": {"confirm": "leave it as it is"}})
    new, changes = re.reapply(recs, {}, dist, common.Lex(), Dex.load())
    assert not new and not changes  # 3 of 7 builds would move: more than 3 points, so nothing is touched


def test_cg_weights_count_a_brought_member_six_times_and_skip_records_left_out() -> None:
    reapply = _tool("builds_reapply")
    records = {"b1/rillaboom": {"brought": True}, "b2/rillaboom": {"brought": False}, "b1/ditto": {"brought": False},
               "b2/ditto": {"brought": False}}  # fmt: skip
    doc = {"teams": [{"battles": [{"brought": [0]}, {"brought": []}],
                      "members": [{"records": ["b1/rillaboom", "b2/rillaboom"]}, {"records": ["b1/ditto", "b2/ditto"]}]}]}  # fmt: skip
    w = reapply.cg_weights(doc, records)
    # Rillaboom: brought once, its builds come from the one record that brought it: (1 + 5 x 1) / 1
    assert w["b1/rillaboom"] == 6.0 and w["b2/rillaboom"] == 0.0
    # Ditto: never brought, both records share the member's single count
    assert w["b1/ditto"] == 0.5 and w["b2/ditto"] == 0.5

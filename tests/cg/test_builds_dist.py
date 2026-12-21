"""The shared no-evidence distributions cleaned of what only a sampled world supported (tools/builds_dist.py), and
the automatic review's Item Clause swap (tools/builds_autoreview.py settle). Skipped when champions_gym (the
installed wheel) is not importable."""

from __future__ import annotations

import pytest

pytest.importorskip("champions_gym")

from tests.cg.test_builds_sweep import _tool  # noqa: E402

POINTS = {"hp": 32, "atk": 32, "def": 2, "spa": 0, "spd": 0, "spe": 0}


@pytest.fixture(autouse=True)
def _no_live_splits(monkeypatch) -> None:
    """The rules under test, not the owner's current splits (assets/sets/build_facts_owner.json changes)."""
    monkeypatch.setattr(_tool("builds_dist"), "owner_item_shares", lambda: {})


def _build(item: str, share: float, ability: str = "Grassy Surge", moves=None, src: dict | None = None) -> dict:
    src = {"moves": "ladder", "item": "world", "ability": "ladder", "nature": "world", "points": "world", **(src or {})}
    return {"share": share, "species": "Rillaboom", "item": item, "ability": ability, "nature": "Adamant",
            "points": dict(POINTS), "moves": moves or ["Grassy Glide", "Wood Hammer", "U-turn", "High Horsepower"],
            "level": 50, "source": src, "reason": ""}  # fmt: skip


def _entry(builds: list[dict], **over) -> dict:
    entry = {"observed": {"items": {"Life Orb": 6}, "items_ruled_out": {"Life Orb": 42}, "abilities": {}},
             "data_items": {"world": {"Miracle Seed": 0.6, "Choice Band": 0.4},
                            "pool": {"Life Orb": 0.5, "Miracle Seed": 0.5},
                            "championsbattledata": {"Choice Band": 0.45, "Assault Vest": 0.28, "Life Orb": 0.14,
                                                    "Miracle Seed": 0.055}},
             "builds": builds}  # fmt: skip
    return {**entry, **over}


def _by_item(entry: dict) -> dict[str, float]:
    out: dict[str, float] = {}
    for b in entry["builds"]:
        out[b["item"]] = round(out.get(b["item"], 0.0) + b["share"], 3)
    return out


def test_item_shares_follow_usage_and_our_determinations_not_the_worlds() -> None:
    dist = _tool("builds_dist")
    entry = _entry([_build("Miracle Seed", 0.5), _build("Choice Band", 0.3), _build("Life Orb", 0.2)])
    cleaned, note = dist.rebalance_items(entry)
    shares = _by_item(cleaned)
    assert shares["Miracle Seed"] < 0.12 and shares["Choice Band"] > 0.5  # the world's 60% Miracle Seed counts for nothing
    assert shares["Life Orb"] < 0.2  # seen 6 times, ruled out 42: 12%, not the pool's 50%
    assert abs(sum(shares.values()) - 1) < 1e-6 and "miracleseed" in note


def test_a_species_with_no_reference_and_no_determination_is_left_as_written() -> None:
    dist = _tool("builds_dist")
    entry = _entry([_build("Miracle Seed", 0.6), _build("Choice Band", 0.4)], observed={},
                   data_items={"world": {"Miracle Seed": 1.0}})  # fmt: skip
    assert dist.rebalance_items(entry) == (entry, None)


def test_an_item_the_owner_said_is_real_is_never_lowered() -> None:
    dist = _tool("builds_dist")
    builds = [{**_build("Shuca Berry", 0.3), "species": "Goodra-Hisui"}, {**_build("Assault Vest", 0.7), "species": "Goodra-Hisui"}]
    entry = _entry(builds, observed={}, data_items={"championsbattledata": {"Assault Vest": 0.95, "Shuca Berry": 0.05}})
    assert _by_item(dist.rebalance_items(entry)[0])["Shuca Berry"] >= 0.29


def test_a_rare_world_only_ability_takes_the_pools_and_a_seen_one_stays() -> None:
    dist = _tool("builds_dist")
    pool = [({"ability": "Thick Fat"}, 9), ({"ability": "Immunity"}, 1)]
    builds = [_build("Leftovers", 0.9, "Thick Fat", src={"ability": "world"}), _build("Chesto Berry", 0.1, "Gluttony", src={"ability": "world"})]
    cleaned, changed = dist.fill_abilities(_entry(builds), pool)
    assert changed == 1 and {b["ability"] for b in cleaned["builds"]} == {"Thick Fat"}
    assert {b["source"]["ability"] for b in cleaned["builds"]} == {"pool"}
    seen = _entry(builds, observed={"abilities": {"Gluttony": 1}})
    assert dist.fill_abilities(seen, pool)[1] == 0  # our battles showed it: not replaced
    greninja = [{**_build("Focus Sash", 0.2, "Battle Bond", src={"ability": "world"}), "species": "Greninja"},
                {**_build("Life Orb", 0.8, "Protean", src={"ability": "world"}), "species": "Greninja"}]  # fmt: skip
    kept, changed = dist.fill_abilities(_entry(greninja), [({"ability": "Protean"}, 10)])
    assert changed == 0 and "Battle Bond" in {b["ability"] for b in kept["builds"]}  # the owner said it is real


def test_item_clause_keeps_the_set_and_changes_only_the_item() -> None:
    auto, common = _tool("builds_autoreview"), _tool("builds_common")
    from pcsa.network.builds import Dex

    lex, dex = common.Lex(), Dex.load()
    band = _build("Choice Band", 0.6, src={"item": "ladder"})
    odd = _build("Miracle Seed", 0.1, moves=["Grassy Glide", "Drum Beating", "U-turn", "Knock Off"])
    vest = _build("Assault Vest", 0.3, moves=["Grassy Glide", "Drum Beating", "U-turn", "High Horsepower"])
    dist = {"Rillaboom": {"builds": [band, odd, vest]}}
    rec = {"species": "Rillaboom", "brought": False,
           "confirmed": {"moves": [], "item": None, "ability": None, "mega": None, "speed": {}, "ruled_out": []}}
    card = {"team": {"confirmed_items": {"Garchomp": {"item": "Choice Band"}}}}
    builds, note = auto.settle(rec, card, dist, lex, dex)
    top = builds[0]
    assert sorted(top["moves"]) == sorted(band["moves"])  # the heaviest set stands
    assert top["item"] == "Assault Vest" and top["source"]["item"] == "authored"  # with the next most held item
    assert "Choice Band" not in {b["item"] for b in builds} and "item replaced" in note
    assert abs(sum(b["share"] for b in builds) - 1) < 1e-6
    # a set with a status move does not take a Choice item or an Assault Vest
    lead = _build("Focus Sash", 0.6, moves=["Grassy Glide", "Leech Seed", "U-turn", "Knock Off"])
    dist = {"Rillaboom": {"builds": [lead, vest, _build("Life Orb", 0.1)]}}
    card = {"team": {"confirmed_items": {"Garchomp": {"item": "Focus Sash"}}}}
    builds, _ = auto.settle(rec, card, dist, lex, dex)
    assert next(b for b in builds if "Leech Seed" in b["moves"])["item"] == "Life Orb"


def test_a_seed_takes_our_own_sighting_before_a_world_build() -> None:
    store = _tool("builds_store")
    world = {**_build("Miracle Seed", 0.6), "share": 0.6}
    seen = {**_build("Choice Band", 0.0), "source": "ladder", "count": 3}
    pool = {**_build("Life Orb", 0.0), "source": "pool", "count": 9}
    card = {"revealed": {"moves": [], "item": None, "ability": None, "mega": None},
            "world_builds": {"builds": [world]}, "pool_matches": [pool, seen]}  # fmt: skip
    order = [(b["item"], src) for b, src, _ in store.candidates(card)]
    assert order[:3] == [("Choice Band", "ladder"), ("Life Orb", "pool"), ("Miracle Seed", "world")]


def test_scores_count_a_guess_only_where_later_battles_could_tell() -> None:
    score = _tool("builds_score")
    later = [{"item": "Life Orb"}, {"item": None, "ruled_out": ["Miracle Seed"]}, {"item": None, "ruled_out": []},
             {"item": "Miracle Seed"}]  # fmt: skip
    assert score.item_score("miracleseed", later) == (1, 3)  # the third battle said nothing about it
    assert score.ability_score("grassysurge", [{"ability": "Grassy Surge"}, {"ability": None}]) == (1, 1)
    assert score.move_score("uturn", [{"moves": ["U-turn", "Grassy Glide", "Knock Off"]}, {"moves": ["U-turn"]}]) == (1, 1)


SPLITS = {
    "cinderace": {"shares": {"Life Orb": 0.34, "Focus Sash": 0.33, "Choice Scarf": 0.33}, "never": ["Wide Lens"]},
    "gholdengo": {"shares": {"Air Balloon": 0.25, "Leftovers": 0.25, "Choice Specs": 0.25, "other": 0.25}},
    "rillaboom": {"shares": {"Choice Band": 1.0}},
    "garchomp": {"raise": {"Rocky Helmet": 0.45}},
    "primarina": {"confirm": "right as it is"},
}


def test_the_owners_item_split_is_taken_as_given(monkeypatch) -> None:
    builds_dist = _tool("builds_dist")
    monkeypatch.setattr(builds_dist, "owner_item_shares", lambda: SPLITS)
    base = {"widelens": 0.4, "lifeorb": 0.3, "focussash": 0.1, "choicescarf": 0.2}
    cinder = builds_dist.owner_split("cinderace", base)
    assert "widelens" not in cinder and abs(sum(cinder.values()) - 1) < 1e-9 and abs(cinder["lifeorb"] - 0.34) < 1e-9
    ghold = builds_dist.owner_split("gholdengo", {"choicespecs": 0.5, "leftovers": 0.2, "shucaberry": 0.2, "lumberry": 0.1})
    assert abs(ghold["choicespecs"] - 0.25) < 1e-9 and abs(ghold["airballoon"] - 0.25) < 1e-9
    assert abs(ghold["shucaberry"] + ghold["lumberry"] - 0.25) < 1e-9  # 'other' over the unnamed items
    assert builds_dist.owner_split("rillaboom", {"choiceband": 0.3, "assaultvest": 0.4, "miracleseed": 0.3}) == {"choiceband": 1.0}
    chomp = builds_dist.owner_split("garchomp", {"rockyhelmet": 0.3, "sitrusberry": 0.5, "focussash": 0.2})
    assert abs(chomp["rockyhelmet"] - 0.45) < 1e-9 and chomp["sitrusberry"] > chomp["focussash"]
    assert builds_dist.owner_split("primarina", {"assaultvest": 0.6, "sitrusberry": 0.4}) == {"assaultvest": 0.6, "sitrusberry": 0.4}

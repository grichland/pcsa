"""tools/builds_damage.py on synthetic hits: a hit inside a build's roll range fits; when no build fits, a known build
of the species that fits comes first, else a plausible constructed one (only Choice Band reaches: the build moves to
Band), else the record is left for review; no nature is neutral; a hit left at 1 HP is skipped; only automatic
records change. Skipped when champions_gym (the installed wheel) or the Champions Gym checkout is missing."""

from __future__ import annotations

import importlib
import json
import sys

import pytest

cg = pytest.importorskip("champions_gym")

from pcsa.common.paths import repo_root  # noqa: E402

BID = "20261222T000000-00000000"
KEY = f"{BID}/garchomp"
OTHER = f"{BID}/dragonite"


def _tool(name: str):
    """A module of tools/ (they import one another by name, from that folder)."""
    tools = str(repo_root() / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    return importlib.import_module(name)


@pytest.fixture(scope="module")
def bd():
    return _tool("builds_damage")


@pytest.fixture(scope="module")
def tab(bd):
    return bd.Tables.load()


@pytest.fixture(scope="module")
def coherence(bd):
    if not (bd.CG_REPO / "tools" / "data" / "check_team.py").is_file():
        pytest.skip("no Champions Gym checkout")
    return bd.coherence_check()


def _settle(bd, tab, coherence, hit, known=()):
    rec = _record("Garchomp", "auto:deduction")
    store = {"records": {KEY: rec}}
    index = {"garchomp": [(b, {p: "pool" for p in b["source"]}, 1.0, "") for b in known]}
    ctx = bd.context(store, KEY, rec, [hit], tab, bd.Lex(), index, coherence)
    return bd.settle(KEY, rec, [hit], ctx)


def _build(item: str = "Rocky Helmet") -> dict:
    return {"species": "Garchomp", "item": item, "ability": "Rough Skin", "nature": "Jolly",
            "points": {"hp": 2, "atk": 32, "def": 0, "spa": 0, "spd": 0, "spe": 32},
            "moves": ["Earthquake", "Dragon Claw", "Stone Edge", "Poison Jab"], "share": 1.0,
            "source": {p: "pool" for p in ("item", "ability", "nature", "points", "moves")},
            "reason": "Pool build."}  # fmt: skip


def _record(species: str, reviewed_by: str) -> dict:
    return {"battle_id": BID, "date": "2026-12-22", "species": species, "brought": True, "reviewed_by": reviewed_by,
            "confirmed": {"moves": ["Earthquake"], "item": None, "item_how": None, "ability": None, "mega": None,
                          "speed": {"min_speed": None, "max_speed": None}, "ruled_out": [], "illusion": None},
            "builds": [_build()]}  # fmt: skip


def _hit(bd, damage: int, after: int | None = None):
    """Their Garchomp's Earthquake on our Dondozo (neutral, nothing else in play)."""
    before = 257
    ours = {
        "stats": {"hp": 257, "atk": 120, "def": 183, "spa": 76, "spd": 87, "spe": 55},
        "stage": {},
        "types": ["water"],
        "ability": "oblivious",
        "item": "leftovers",
        "status": "",
        "entered": False,
        "species": "dondozo",
        "busted": False,
    }
    their = {"stage": {}, "status": "", "types": None, "pct": 100, "item_lost": False, "faints": 0,
             "flash_fire": False, "we_moved": False, "faints_in": 0, "first_type": "ground", "charged": False}  # fmt: skip
    return bd.Hit(key=KEY, turn=1, move="earthquake", mon="garchomp", form="garchomp", our_mon="dondozo",
                  before=before, after=before - damage if after is None else after, max_hp=257, result=0,
                  hp_rows=1, their=their, ours=ours)  # fmt: skip


def _range(bd, tab, item: str = "Rocky Helmet") -> tuple[int, int]:
    got = bd.damage_range(_hit(bd, 1), _build(item), tab)
    assert got is not None
    return got


def test_a_hit_inside_the_range_fits(bd, tab):
    lo, hi = _range(bd, tab)
    assert 0 < lo < hi < 257
    assert bd.fits(_hit(bd, (lo + hi) // 2), _build(), tab) is True
    assert bd.fits(_hit(bd, hi + 5), _build(), tab) is False


def test_damage_only_choice_band_reaches_moves_the_build_to_band(bd, tab, coherence):
    lo, hi = _range(bd, tab, "Choice Band")
    assert hi > _range(bd, tab)[1] * 1.4
    out = _settle(bd, tab, coherence, _hit(bd, (lo + hi) // 2))
    assert out.kind == "constructed"
    assert out.builds and out.builds[0]["item"] == "Choice Band"
    assert out.builds[0]["source"]["item"] == "authored"
    assert "earthquake did" in out.builds[0]["reason"]
    assert abs(sum(b["share"] for b in out.builds) - 1) < 1e-9


def test_a_known_build_that_fits_comes_first(bd, tab, coherence):
    lo, hi = _range(bd, tab, "Choice Band")
    band = {
        **_build("Choice Band"),
        "moves": ["Earthquake", "Outrage", "Stone Edge", "Fire Fang"],
    }
    out = _settle(bd, tab, coherence, _hit(bd, (lo + hi) // 2), known=[band, _build("Life Orb")])
    assert out.kind == "known build"
    assert [(b["item"], b["nature"]) for b in out.builds] == [("Choice Band", "Jolly")]
    assert out.builds[0]["share"] == 1.0
    assert "earthquake did" in out.builds[0]["reason"]


def test_nothing_plausible_is_left_for_review(bd, tab, coherence):
    out = _settle(bd, tab, coherence, _hit(bd, 2 * _range(bd, tab, "Choice Band")[1]))
    assert out.kind == "fits nothing"
    assert out.builds is None


def test_no_neutral_nature_is_offered(bd, tab):
    natures = bd.nature_choices({"atk"}, {"atk"}, tab) + bd.nature_choices({"atk", "spa"}, {"atk", "spa"}, tab)
    assert natures
    assert all(tab.dex.natures[n][0] and tab.dex.natures[n][0] != tab.dex.natures[n][1] for n in natures)
    assert set(bd.nature_choices({"atk"}, {"atk"}, tab)) == {"adamant", "careful", "impish", "jolly"}


def test_a_hit_left_at_one_hp_is_skipped(bd, tab):
    hit = _hit(bd, 0, after=1)
    hit.before = 200
    assert bd.hit_skip(hit, tab) == "1 HP left (Focus Sash, Sturdy or Endure)"
    assert bd.hit_skip(_hit(bd, 60), tab) is None


def test_only_automatic_records_change(bd, tab, coherence, tmp_path, monkeypatch):
    lo, hi = _range(bd, tab, "Choice Band")
    auto, agent = _record("Garchomp", "auto:deduction"), _record("Garchomp", "agent:batch-1")
    common = _tool("builds_common")
    store = tmp_path / "store.json"
    store.write_text(json.dumps({"schema": common.STORE_SCHEMA, "records": {KEY: auto, OTHER: agent}}), "utf-8")

    def gather(_store, recs, _lex, _tab):
        hits = {}
        for k in recs:
            h = _hit(bd, (lo + hi) // 2)
            h.key = k
            hits[k] = [h]
        return hits, bd.Counter()

    monkeypatch.setattr(bd, "gather", gather)
    out = tmp_path / "fixes.json"
    assert bd.main(["--store", str(store), "apply", "--label", "test", "--out", str(out)]) == 0
    fixes = json.loads(out.read_text("utf-8"))
    assert fixes["schema"] == "pcsa-builds-review/1"
    assert list(fixes["records"]) == [KEY]
    assert fixes["records"][KEY]["reviewed_by"].startswith("auto:deduction; damage fixes")

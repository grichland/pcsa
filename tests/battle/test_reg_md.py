"""Reg M-D's content in the STOPGAP tables and the code that reads them: the new rows, Mega forms per Tatsugiri form,
the balance patch's accuracies, and the names the reader and the sprite references use."""

from __future__ import annotations

import json

import pytest

from pcsa.battle import game, names
from pcsa.battle.ids import to_id
from pcsa.common import paths
from pcsa.events.live_ids import mega_form, preview_id
from pcsa.phone import log_vocab

NEW_SPECIES = (
    "grumpig flygon zangoose seviper kecleon regirock regice registeel regigigas regieleki regidrago latias latios "
    "heatran porygonz cryogonal cobalion terrakion virizion greninjabond grafaiai flamigo dondozo tatsugiri "
    "tatsugiridroopy tatsugiristretchy latiasmega latiosmega heatranmega tatsugiricurlymega tatsugiridroopymega "
    "tatsugiristretchymega"
).split()
NEW_ITEMS = (
    "choiceband choicespecs assaultvest weaknesspolicy toxicorb flameorb adrenalineorb mirrorherb latiasite latiosite "
    "heatranite tatsugirinite"
).split()
NEW_MOVES = "conversion conversion2 crushgrip doodle dragonenergy lusterpurge magmastorm mistball orderup thundercage"


def test_the_new_rows_are_in_the_tables() -> None:
    assert set(NEW_SPECIES) <= set(game.dex())
    assert set(NEW_ITEMS) <= set(game.cg_table("items"))
    assert set(NEW_MOVES.split()) <= set(game.cg_table("moves"))
    assert "specialorder" in game.cg_table("abilities")


def test_the_header_names_the_appended_rows() -> None:
    head = json.loads((paths.assets_dir() / "game" / "cg" / "species.json").read_text(encoding="utf-8"))["_header"]
    assert set(NEW_SPECIES) <= set(head["appended"][-1]["rows"])


def test_megas_follow_cg_values() -> None:
    assert game.species_entry("tatsugiridroopymega")["abilities"] == {"0": "Special Order"}
    assert game.species_entry("heatranmega")["abilities"] == {"0": "Water Compaction"}
    assert game.species_entry("latiasmega")["requiredItem"] == "Latiasite"
    assert game.species_entry("greninjabond")["abilities"] == {"0": "Battle Bond"}


@pytest.mark.parametrize("move,accuracy", [("rockslide", 95), ("screech", 100), ("metalsound", 100),
                                           ("steelwing", 100), ("frostbreath", 100)])  # fmt: skip
def test_balance_patch_accuracies(move: str, accuracy: int) -> None:
    assert game.cg_table("moves")[move]["accuracy"] == accuracy


@pytest.mark.parametrize(
    "species,mega",
    [("tatsugiri", "Tatsugiri-Curly-Mega"), ("tatsugiridroopy", "Tatsugiri-Droopy-Mega"),
     ("tatsugiristretchy", "Tatsugiri-Stretchy-Mega"), ("latias", "Latias-Mega"), ("heatran", "Heatran-Mega")],
)  # fmt: skip
def test_one_stone_three_megas(species: str, mega: str) -> None:
    stone = {"latias": "latiasite", "heatran": "heatranite"}.get(species, "tatsugirinite")
    assert game.mega_form_for_stone(species, stone) == mega


def test_a_mega_row_names_the_form_only_when_the_form_is_known() -> None:
    assert mega_form("Mega Tatsugiri", "tatsugiridroopy") == "tatsugiridroopymega"
    assert mega_form("Mega Tatsugiri", "tatsugiri") is None  # Curly or an unread form: CG resolves it (LIVE rule 13)
    assert mega_form("Mega Latias", "latias") == "latiasmega"
    assert mega_form("Mega Meowstic", "meowstic") is None  # unchanged: as before M-D


def test_preview_names_of_the_new_forms() -> None:
    assert preview_id("Tatsugiri Droopy Form") == "tatsugiridroopy"
    assert preview_id("Tatsugiri Curly Form") == "tatsugiri"
    assert preview_id("Porygon-Z") == "porygonz"
    assert preview_id("Tatsugiri-Droopy-Mega") == "tatsugiri"  # a Mega form at preview is its base species
    assert names.showdown_species("Mega Tatsugiri").status == "ambiguous"


@pytest.mark.parametrize(
    "kind,name",
    [("MON", "Latias"), ("MON", "Mega Heatran"), ("MON", "Porygon-Z"), ("ITEM", "Choice Specs"),
     ("ITEM", "Weakness Policy"), ("ITEM", "Tatsugirinite"), ("ABILITY", "Special Order"), ("MOVE", "Order Up")],
)  # fmt: skip
def test_the_log_reader_knows_the_new_names(kind: str, name: str) -> None:
    assert log_vocab.valid_name(kind, name)


def test_sprite_references_cover_the_new_species() -> None:
    import numpy as np

    folder = paths.assets_dir() / "sprites"
    preview = {to_id(names.showdown_species(str(n)).species) for n in np.load(folder / "preview_refs.npz")["names"]}
    log = {to_id(str(n)) for n in np.load(folder / "log_refs.npz")["names"]}
    plain = [s for s in NEW_SPECIES if not s.endswith("mega") and s != "greninjabond"]  # Bond: Greninja's sprite
    assert set(plain) <= preview
    assert set(plain) | {s for s in NEW_SPECIES if s.endswith("mega")} <= log

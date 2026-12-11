"""Our own team's species when the card sprite names no form."""

from __future__ import annotations

from pcsa.live.team_read import resolve_species
from pcsa.phone.team_sheet import ReadField, RosterMember


def _member(name: str, moves: tuple[str, ...], form: str | None = None) -> RosterMember:
    field = lambda v: ReadField(v, "known", 1.0, (0, 0, 1, 1))  # noqa: E731
    return RosterMember(
        0, field(name), field("Levitate"), field("Rocky Helmet"), tuple(field(m) for m in moves), form=form
    )


def test_a_rotom_without_a_sprite_form_takes_its_signature_moves_form() -> None:
    """Team 5, run 20261206-223311-run: Rotom-Wash was sent to CG as plain Rotom (Electric/Ghost)."""
    wash = ("Volt Switch", "Will-O-Wisp", "Hydro Pump", "Pain Split")
    assert resolve_species(_member("Rotom", wash)) == "Rotom-Wash"
    assert resolve_species(_member("Rotom", ("Volt Switch", "Overheat", "Will-O-Wisp", "Pain Split"))) == "Rotom-Heat"
    assert resolve_species(_member("Rotom", ("Volt Switch", "Will-O-Wisp", "Pain Split", "Thunderbolt"))) == "Rotom"
    assert (
        resolve_species(_member("Rotom", ("Hydro Pump", "Overheat", "Volt Switch", "Pain Split"))) == "Rotom"
    )  # two forms
    assert resolve_species(_member("Rotom", wash, form="Rotom-Heat")) == "Rotom-Heat"  # the sprite's form wins
    assert (
        resolve_species(_member("Heatran", ("Magma Storm", "Hydro Pump", "Earth Power", "Dark Pulse"))) == "Heatran"
    )


def test_a_stored_sheet_with_plain_rotom_is_adopted_as_its_form() -> None:
    """Run 20261206-225624-run began at team selection and adopted the sheet stored before the fix: Rotom again."""
    from pcsa.common import paths
    from pcsa.live.team_read import previous_team

    stored = paths.repo_root() / "tests" / "fixtures" / "own_team_rotom"
    names = ("Salamence", "Golisopod", "Heatran", "Rotom", "Mamoswine", "Cinderace")
    items = ("Salamencite", "Golisopite", "Air Balloon", "Rocky Helmet", "Focus Sash", "Choice Scarf")
    found = previous_team(stored, names, items)
    assert found is not None and [m.species for m in found[0].members][3] == "Rotom-Wash"
    assert [m.name for m in found[0].members] == list(names)  # the card name stays


def test_a_base_species_the_stats_cannot_be_is_the_form_they_fit() -> None:
    """Team 5, run 20261206-235018-run: Goodra-Hisui (120 Def with no points) went to CG as Goodra, a pure Dragon."""
    from pcsa.live.team_read import form_from_card

    hisui = {"hp": 187, "atk": 108, "def": 120, "spa": 178, "spd": 170, "spe": 82}
    moves = ("Flash Cannon", "Ice Beam", "Thunderbolt", "Flamethrower")
    assert form_from_card("Goodra", hisui, moves) == "Goodra-Hisui"
    assert form_from_card("Goodra", None, moves) == "Goodra"  # no stats read: the name as written
    assert form_from_card("Goodra", {**hisui, "def": None}, moves) == "Goodra"
    plain = {"hp": 197, "atk": 108, "def": 90, "spa": 178, "spd": 170, "spe": 100}
    assert form_from_card("Goodra", plain, moves) == "Goodra"
    wash = {"hp": 157, "atk": 76, "def": 174, "spa": 125, "spd": 127, "spe": 108}  # Rotom's forms share stats
    assert form_from_card("Rotom", wash, ("Volt Switch", "Will-O-Wisp", "Hydro Pump", "Pain Split")) == "Rotom-Wash"
    assert (
        form_from_card("Salamence", {"hp": 171, "atk": 205, "def": 101, "spa": 117, "spd": 100, "spe": 152}, ())
        == "Salamence"
    )

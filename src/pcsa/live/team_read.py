"""Read our own team from the lobby's team pages, then return to the same lobby. Also the Player's OwnTeam."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

from pcsa.battle import game
from pcsa.battle.ids import to_id
from pcsa.battle.names import FORMES_OF, showdown_species
from pcsa.battle.stats import nature_name, solve_points
from pcsa.battle.teams import OwnMember, Team, export_text, teambuilder_team
from pcsa.common import log, paths
from pcsa.common.clock import Deadline
from pcsa.common.config import TimingConfig
from pcsa.common.errors import Recoverable
from pcsa.common.types import Observation, Screen
from pcsa.decide.api import TEAM_SIZE, OwnTeam
from pcsa.phone import fields as f
from pcsa.phone.adb import Frame
from pcsa.phone.screens import to_reference
from pcsa.phone.team_sheet import RosterMember, TeamReader, TeamSheet
from pcsa.phone.texts import Texts

TEAM_LABEL_REGION = (1400, 450, 1900, 720)
TEAM_HEADER_REGION = (330, 120, 2100, 210)
STATS_TAB_REGION = (1200, 200, 1560, 280)
PAGE_SCREENS = {
    Screen.TEAM_LIST: "list",
    Screen.TEAM_MENU: "menu",
    Screen.TEAM_DETAILS: "details",
    Screen.TEAM_STATS: "stats",
}
MEMBER_FIELDS = ("ability", "item", "stats", "points", "nature")
STATS = ("hp", "atk", "def", "spa", "spd", "spe")


# A Rotom form's own move names it when the card sprite did not (Team 5, run 20261206-223311-run: Rotom-Wash went
# to CG as plain Rotom, Electric/Ghost)
ROTOM_MOVES = {"hydropump": "Rotom-Wash", "overheat": "Rotom-Heat", "blizzard": "Rotom-Frost",
               "airslash": "Rotom-Fan", "leafstorm": "Rotom-Mow"}  # fmt: skip


def resolve_species(member: RosterMember) -> str:
    """The sprite's form when it is a form of the named species; the card name shows no forms. A Rotom without a
    sprite form takes the form of its signature move, when exactly one form's move is on the card."""
    named = showdown_species(member.name.value or "").species
    if member.form and game.base_name(to_id(member.form)) == game.base_name(to_id(named)):
        return member.form
    stats = member.stats.stats if member.stats else None
    return form_from_card(named, stats, tuple(move.value for move in member.moves))


def form_from_card(species: str, stats: dict | None, moves: tuple[str | None, ...]) -> str:
    """A base species the card's stats cannot belong to, as the one form they fit (Team 5's Goodra, run
    20261206-235018-run: 120 Def with no points is Goodra-Hisui's); where the stats do not decide (Rotom's forms
    share theirs), the form of its signature move."""
    forms = list(dict.fromkeys(FORMES_OF.get(species, ())))
    if forms and stats and all(v is not None for v in stats.values()):

        def fits(name: str) -> bool:
            base = game.species_entry(to_id(name)).get("baseStats")
            return bool(base) and solve_points(base, stats) is not None

        fitting = [f for f in forms if fits(f)]
        if not fits(species) and len(fitting) == 1:
            return fitting[0]
    return form_from_moves(species, moves)


def form_from_moves(species: str, moves: tuple[str | None, ...]) -> str:
    """Plain Rotom as the one form whose signature move it holds; any other species unchanged."""
    if species != "Rotom":
        return species
    forms = {ROTOM_MOVES[m] for m in (to_id(move or "") for move in moves) if m in ROTOM_MOVES}
    return forms.pop() if len(forms) == 1 else species


def base_stats_of(member: RosterMember) -> dict | None:
    return game.species_entry(to_id(resolve_species(member))).get("baseStats")


def _complete(values: dict) -> dict | None:
    return dict(values) if values and all(v is not None for v in values.values()) else None


def _points(m: RosterMember, stats: dict | None) -> tuple[dict | None, str | None]:
    """The read stat points and nature; unread points are solved from the stats (a spread-less export gets the
    wrong max HP)."""
    read = _complete(m.stats.points) if m.stats else None
    nature = m.stats.nature if m.stats else None
    if read is not None or stats is None:
        return read, nature
    base = base_stats_of(m)
    solved = solve_points(base, stats) if base else None
    if solved is None or any(v is None for v in solved[0].values()):
        return None, nature
    return dict(solved[0]), nature or nature_name(solved[1])


def from_sheet(sheet: TeamSheet) -> Team:
    """The battle's view of the sheet: species resolved, unread fields as None."""
    members = []
    for m in sheet.members:
        stats = m.stats
        complete = _complete(stats.stats) if stats else None
        points, nature = _points(m, complete)
        members.append(
            OwnMember(
                roster_index=m.roster_index,
                name=m.name.value or f"row{m.roster_index + 1}",
                species=resolve_species(m),
                ability=m.ability.value if m.ability.status == "known" else None,
                item=m.item.value if m.item.status == "known" else None,
                moves=tuple(move.value if move.status == "known" else None for move in m.moves),
                stats=complete,
                points=points,
                nature=nature,
            )
        )
    return Team(sheet.team_name, tuple(members))


def own_team(team: Team | None, roster: tuple[str | None, ...] = (), picks: list[int] | None = None) -> OwnTeam:
    """The Player's view of our team. Without a sheet read only the selection screen's names are known."""
    chosen = tuple(picks) if picks else None
    if team is None:
        names = tuple(n or f"row{i + 1}" for i, n in enumerate(roster))
        return OwnTeam("", names, chosen, ("team",))
    unread = [f"{m.name}.{key}" for m in team.members for key in MEMBER_FIELDS if getattr(m, key) is None]
    unread += [f"{m.name}.move{k}" for m in team.members for k, move in enumerate(m.moves) if not move]  # row k
    unread += [f"{m.name}.stats" for m in team.members
               if m.stats and any(not isinstance(m.stats.get(s), int) for s in STATS)]  # fmt: skip
    return OwnTeam(export_text(teambuilder_team(team)), team.names, chosen, tuple(unread))


class TeamReadSession:
    def __init__(self, phone, timing: TimingConfig) -> None:
        self.phone = phone
        self.timing = timing
        self.reader = TeamReader(phone.reader)

    def _capture(self, expected: set[str]) -> tuple[Observation, Frame, str]:
        for _ in range(self.timing.team_capture_attempts):
            self.phone.clock.sleep(self.timing.team_menu_settle_s)
            obs, frame = self.phone.observe("team-read")
            stage = (
                "lobby"
                if obs.screen == Screen.LOBBY
                else PAGE_SCREENS.get(obs.screen) or f.team_page(Texts(obs.texts))
            )
            if stage in expected:
                return obs, frame, stage
        raise Recoverable(f"team pages did not reach {sorted(expected)}")

    def _tap_label(self, obs: Observation, pattern: str, region, name: str) -> str:
        found = Texts(obs.texts, self.phone.reader.min_confidence).find(pattern, region)
        if len(found) != 1:
            raise Recoverable(f"team page control {name} is missing or ambiguous")
        tap = self.phone.executor.point_at_box(name, found[0])
        self.phone.executor.execute([tap], obs.screen, self.phone.device, self.phone.clock, 0.0, Texts(obs.texts))
        return found[0].text.strip()

    def read(self) -> tuple[TeamSheet, Team]:
        obs, _, _ = self._capture({"lobby"})
        team_name = self._tap_label(obs, r"team\s+\d+", TEAM_LABEL_REGION, "team_selector")
        try:
            obs, _, stage = self._capture({"list", "menu"})
        except Recoverable:  # the lobby can ignore the first tap
            obs, _, _ = self._capture({"lobby"})
            self._tap_label(obs, r"team\s+\d+", TEAM_LABEL_REGION, "team_selector")
            obs, _, stage = self._capture({"list", "menu"})
        if stage == "list":
            for _ in range(2):
                self._tap_label(obs, re.escape(team_name.casefold()), TEAM_HEADER_REGION, "team_header")
                obs, _, stage = self._capture({"list", "menu"})
                if stage == "menu":
                    break
            if stage != "menu":
                raise Recoverable("the selected team's menu did not open")
        self._tap_label(obs, r"view details", f.TEAM_MENU, "view_details")
        obs, frame, _ = self._capture({"details"})
        sheet = self.reader.read_details(to_reference(frame.image, self.phone.profile.viewport), list(obs.texts))
        if sheet is None:
            raise Recoverable("the team details page could not be read")
        if sheet.team_name is None:  # the header's number unread ("Team" alone): the lobby's label named it
            sheet = replace(sheet, team_name=team_name)
        self._tap_label(obs, r"stats", STATS_TAB_REGION, "stats_tab")
        try:
            obs, frame, _ = self._capture({"stats"})
        except Recoverable:  # a tap as the page slides in is ignored (seen with scrcpy's immediate frames)
            obs, _, _ = self._capture({"details"})
            self._tap_label(obs, r"stats", STATS_TAB_REGION, "stats_tab")
            obs, frame, _ = self._capture({"stats"})
        with_stats = self.reader.read_stats(
            to_reference(frame.image, self.phone.profile.viewport), list(obs.texts), sheet, base_stats_of
        )
        sheet = with_stats or sheet
        self._back_to_lobby()
        log.event(
            "team_read",
            name=sheet.team_name,
            completeness=round(sheet.completeness, 2),
            issues=list(sheet.issues),
            stats_issues=list(sheet.stats_issues),
        )
        team = from_sheet(sheet)
        return sheet, fill_from_previous(team, paths.runs_dir()) if sheet.completeness < 1 else team

    def _back_to_lobby(self) -> None:
        self.phone.navigator.reach(Screen.LOBBY, Deadline.after(self.phone.clock, self.timing.team_read_budget_s))


def previous_team(runs: Path, roster: tuple, items: tuple) -> tuple[Team, Path] | None:
    """The team sheet an earlier run read, when team selection shows the same six Pokémon holding the same six items.
    A run that starts after a battle (Continue Battling) never passes the lobby, where the sheet is read."""
    if len(roster) != TEAM_SIZE or len(items) != TEAM_SIZE or not all(roster) or not all(items):
        return None
    for path in sorted(runs.glob("*/own_team.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        record = json.loads(path.read_text(encoding="utf-8")).get("team") or {}
        members = tuple(OwnMember(**m) for m in record.get("members", []))
        # a sheet stored before forms were read from moves (Team 5's Rotom-Wash, stored as Rotom)
        members = tuple(replace(m, species=form_from_card(m.species, m.stats, tuple(m.moves))) for m in members)
        if any(None in m.moves for m in members):
            continue  # an incomplete read is never the one taken
        same = len(members) == TEAM_SIZE and all(
            to_id(m.name) == to_id(name) and to_id(m.item or "") == to_id(game.canonical_item(item) or item)
            for m, name, item in zip(members, roster, items, strict=True)
        )
        if same:
            return Team(record.get("name"), members), path
    return None


def fill_from_previous(team: Team, runs: Path) -> Team:
    """An incomplete read's unread moves taken from an earlier complete read of the same team (same six, same
    items), where every move read now is in that sheet (moto g play, 2 Dec 2026: Drampa's Draco Meteor unread)."""
    found = previous_team(runs, team.names, tuple(m.item or "" for m in team.members))
    if found is None:
        return team
    members = []
    for now, before in zip(team.members, found[0].members, strict=True):
        read = {to_id(m) for m in now.moves if m}
        earlier = [m for m in before.moves if m]
        if None in now.moves and len(earlier) == len(now.moves) and read <= {to_id(m) for m in earlier}:
            log.event("team_moves_from_previous_run", member=now.name, moves=earlier, source=str(found[1]))
            now = replace(now, moves=tuple(earlier))
        members.append(now)
    return Team(team.name, tuple(members))


def roster_unread(s, obs: Observation, seconds_left: int | None, wait_until_s: float) -> bool:
    """True: none of our six names reads and no sheet is held, so the lineup would be chosen blind; wait for
    another frame while more than `wait_until_s` selection seconds are left (run 20261202-210150-tower: Android
    dimmed the game while its update dialog came up, and the lineup went out with no team for CG)."""
    if s.team is not None or any(obs.fields.get("roster") or ()):
        return False
    previous = s.previous.screen if s.previous is not None else None
    if seconds_left is None and previous == Screen.TEAM_SELECT:
        return False  # no timer read twice: do not wait blind
    if seconds_left is not None and seconds_left <= wait_until_s:
        return False
    log.warning("team_select_roster_unread", timer=obs.fields.get("timer"), frame=obs.frame_id)
    return True


def tap_lineup(s, obs: Observation, plan: list) -> None:
    """A lineup plan ending in Done, then a wait before the next screen check. The frame taken at once after Done
    still showed team selection (3/3) in every battle of runs 20261204-151740-run to 20261204-164939-run, and the
    second Done "repairing" it was followed within 0.7 s (its tap plus a frame read) by the prep screen already
    drawn: the first Done had gone through and the second landed on Standing By."""
    s.execute(plan, Screen.TEAM_SELECT, obs)
    s.clock.sleep(s.agent.timing.team_done_wait_s)


def adopt_previous_team(s, obs: Observation) -> None:
    """No sheet read yet (the run began after a battle): an earlier run's, when names and items all match."""
    if s.team is not None:
        return
    found = previous_team(paths.runs_dir(), tuple(obs.fields.get("roster", ())), tuple(obs.fields.get("items", ())))
    if found is not None:
        s.team, source = found
        s.state.team_record = s.team.record()
        log.event("team_from_previous_run", source=str(source), names=list(s.team.names))

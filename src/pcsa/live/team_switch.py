"""Select the team slot `run.team` names, from the lobby, before the sheet is read and before matchmaking.

Lobby label -> team list -> the team's header -> Select this team -> the lobby, whose label must then name the team.
The list opens on about five teams around the selected one. A team beyond its edge is reached by selecting the
furthest filled team on that side first: the list then opens further along. Every control is found by its text.
What cannot be confirmed ends the run (SafetyStop): matchmaking never starts with another team.
"""

from __future__ import annotations

import re

from pcsa.battle.teams import Team
from pcsa.common import log
from pcsa.common.errors import Recoverable, SafetyStop
from pcsa.common.types import Observation, Screen
from pcsa.live.team_read import TEAM_HEADER_REGION, TEAM_LABEL_REGION, TeamReadSession
from pcsa.phone import fields as f
from pcsa.phone.ocr import TextBox, normalize_text
from pcsa.phone.team_sheet import TeamSheet
from pcsa.phone.texts import Texts

SLOT = r"team\s+(\d+)"
SELECT = r"select this team"
# The screens the game may show after Select this team. No recorded run has tapped it: anything else stops the run.
AFTER_SELECT = {"lobby", "list"}
COLUMN_HALF_WIDTH = 170  # a team's column on the list, around its header (columns are 356 px apart)
COLUMN_ROWS = (215, 960)  # its six cards, top to bottom
MAX_SELECTIONS = 4

# Screens a run with run.team may start on: the way to the lobby from them starts no matchmaking.
START_SCREENS = frozenset(
    {Screen.LOBBY, Screen.TITLE, Screen.HOME, Screen.BATTLE_MODES, Screen.RANKED_FORMATS, Screen.TEAM_LIST,
     Screen.TEAM_MENU, Screen.TEAM_DETAILS, Screen.TEAM_STATS}
)  # fmt: skip


def slot(name: str | None) -> int | None:
    """The number in "Team 3"; None for anything else."""
    match = re.fullmatch(SLOT, normalize_text(name or ""))
    return int(match[1]) if match else None


def lobby_slot(obs: Observation, min_confidence: float = 0.8) -> int | None:
    """The slot the lobby's team card names; None when it is not read."""
    found = Texts(obs.texts, min_confidence).find(SLOT, TEAM_LABEL_REGION)
    return slot(found[0].text) if len(found) == 1 else slot(obs.fields.get("team_label"))


def unconfirmed(s) -> bool:
    """run.team is set and this run has not read that team's sheet."""
    wanted = s.agent.run.team
    return bool(wanted) and (s.team is None or slot(s.team.name) != slot(wanted))


def needed(s, obs: Observation) -> bool:
    """On the lobby: run.team is unconfirmed, or the lobby now names another slot."""
    wanted = s.agent.run.team
    return unconfirmed(s) or bool(wanted) and lobby_slot(obs) not in (None, slot(wanted))


def headers(texts: Texts) -> dict[int, TextBox]:
    """The teams on the list's screen, by slot; a number read twice is left out."""
    found: dict[int, list[TextBox]] = {}
    for box in texts.find(SLOT, TEAM_HEADER_REGION):
        found.setdefault(slot(box.text) or 0, []).append(box)
    return {number: boxes[0] for number, boxes in found.items() if number and len(boxes) == 1}


def filled(texts: Texts, header: TextBox) -> bool:
    """A Pokémon's name shows on a card under this header."""
    x = round(header.center[0])
    cards = (x - COLUMN_HALF_WIDTH, COLUMN_ROWS[0], x + COLUMN_HALF_WIDTH, COLUMN_ROWS[1])
    return any(re.search(r"[a-z]{3}", box.norm) for box in texts.any_text(cards))


def next_selection(texts: Texts, wanted: int, current: int) -> int | None:
    """The slot to select on this list: the wanted one, or the furthest filled one towards it; None: no way there."""
    shown = headers(texts)
    usable = [n for n, header in shown.items() if filled(texts, header)]
    if wanted in shown:
        return wanted if wanted in usable else None
    towards = [n for n in usable if (wanted < n < current if wanted < current else current < n < wanted)]
    return min(towards, key=lambda n: abs(n - wanted)) if towards else None


class TeamSwitch(TeamReadSession):
    def select(self, team: str) -> None:
        """Returns once the lobby names `team`; SafetyStop when that cannot be confirmed."""
        try:
            self._select(team)
        except Recoverable as error:
            raise SafetyStop(
                f"{team} could not be selected: {error}. The run's last team-read frames show the screen; select "
                f"{team} on the phone and start again without run.team"
            ) from error

    def _select(self, team: str) -> None:
        wanted = slot(team)
        assert wanted is not None  # the setting's own check
        for selections in range(MAX_SELECTIONS + 1):
            obs, current = self._lobby()
            if current == wanted:
                log.event("team_selected", team=team, selections=selections)
                return
            if selections < MAX_SELECTIONS:
                self._select_towards(obs, wanted, current)
        raise Recoverable(f"the lobby still shows Team {current} after {MAX_SELECTIONS} selections")

    def _lobby(self) -> tuple[Observation, int]:
        for _ in range(self.timing.team_capture_attempts):
            obs, _, _ = self._capture({"lobby"})
            current = lobby_slot(obs, self.phone.reader.min_confidence)
            if current is not None:
                return obs, current
        raise Recoverable("the lobby's team label could not be read")

    def _select_towards(self, obs: Observation, wanted: int, current: int) -> None:
        obs, stage = self._tap_through(obs, "lobby", SLOT, TEAM_LABEL_REGION, "team_selector", {"list", "menu"})
        if stage == "menu":  # the selected team's own menu opened: close it for the list
            obs, _ = self._tap_through(obs, "menu", r"cancel", f.TEAM_MENU, "cancel", {"list"})
        texts = Texts(obs.texts, self.phone.reader.min_confidence)
        number = next_selection(texts, wanted, current)
        if number is None:
            raise Recoverable(f"the team list shows no filled Team {wanted} (slots read: {sorted(headers(texts))})")
        log.event("team_select", frm=current, select=number, wanted=wanted)
        header = rf"team\s+{number}"
        obs, _ = self._tap_through(obs, "list", header, TEAM_HEADER_REGION, "team_header", {"menu"})
        _, stage = self._tap_through(obs, "menu", SELECT, f.TEAM_MENU, "select_team", AFTER_SELECT)
        if stage == "list":
            self._back_to_lobby()

    def _tap_through(
        self, obs: Observation, stage: str, pattern: str, region, name: str, expected: set[str]
    ) -> tuple[Observation, str]:
        """Tap a labelled control and wait for the page behind it; once more when `stage` is still shown."""
        self._tap_label(obs, pattern, region, name)
        try:
            obs, _, reached = self._capture(expected)
        except Recoverable:
            try:
                obs, _, _ = self._capture({stage})
            except Recoverable:
                raise Recoverable(f"after the tap on {name} the game showed a screen pcsa does not know") from None
            self._tap_label(obs, pattern, region, name)
            obs, _, reached = self._capture(expected)
        return obs, reached


def read_selected(s) -> tuple[TeamSheet, Team]:
    """The sheet of the team the run plays: run.team selected first, and the sheet read must be that team's."""
    wanted = s.agent.run.team
    if wanted:
        TeamSwitch(s.phone, s.agent.timing).select(wanted)
    sheet, team = TeamReadSession(s.phone, s.agent.timing).read()
    if wanted and slot(sheet.team_name) != slot(wanted):
        raise SafetyStop(f"run.team is {wanted} but the team sheet read is {sheet.team_name}'s")
    return sheet, team


def check_start(s, obs: Observation) -> None:
    """Before the walk to the lobby: from a battle or its end screens that walk goes through Continue Battling."""
    if not unconfirmed(s):
        return
    for _ in range(s.agent.timing.team_capture_attempts):  # a frame between two screens reads as something else
        if obs.screen in START_SCREENS:
            return
        s.pause()
        obs, _ = s.observe("start")
    if obs.screen not in START_SCREENS:
        raise SafetyStop(
            f"run.team is {s.agent.run.team}: start the run on the Ranked Singles lobby, not {obs.screen}"
        )


def check_continue(s) -> None:
    """Continue Battling keeps the game's team, so it is only tapped once run.team is confirmed."""
    if unconfirmed(s):
        raise SafetyStop(f"run.team is {s.agent.run.team} but not selected yet: return to the lobby and start again")

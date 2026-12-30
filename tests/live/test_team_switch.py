"""run.team: the slot is selected through the recorded team pages, confirmed on the lobby, or the run stops.

The screens are the OCR boxes of recorded frames (tests/fixtures/team_switch; frames.json names the sources). What
follows Select this team was never recorded: the tests cover the lobby, the list, and a screen pcsa does not know."""

from __future__ import annotations

import json
import random
from types import SimpleNamespace

import numpy as np
import pytest

from pcsa.common import paths
from pcsa.common.clock import FakeClock
from pcsa.common.config import Viewport
from pcsa.common.errors import ConfigError, SafetyStop
from pcsa.common.types import Observation, Screen
from pcsa.live import handlers, team_switch
from pcsa.live.device import Transport
from pcsa.live.fake import Step
from pcsa.live.taps import Executor, TapPolicy
from pcsa.live.team_read import TeamReadSession
from pcsa.live.team_switch import TeamSwitch, lobby_slot, next_selection
from pcsa.phone.ocr import REFERENCE, TextBox
from pcsa.phone.screens import classify
from pcsa.phone.texts import Texts
from tests.configs import shipped
from tests.live.session_harness import run_script
from tests.live.test_session import end_of_battle, lobby_to_team_select, turn

FIXTURE = paths.repo_root() / "tests" / "fixtures" / "team_switch"
BOXES = {
    name.removesuffix(".jpg"): [TextBox(b["text"], b["confidence"], tuple(b["bounds"])) for b in boxes]
    for name, boxes in json.loads((FIXTURE / "ocr_cache.json").read_text(encoding="utf-8")).items()
}
BLANK = np.zeros((REFERENCE[1], REFERENCE[0], 3), np.uint8)
UNKNOWN = [TextBox("Something new", 0.99, (1000, 500, 1300, 560))]


class Game:
    """The team pages as recorded; also the phone's device, reader and navigator."""

    min_confidence = 0.8

    def __init__(self, selected: int, after: str = "lobby", ignore: tuple[str, ...] = (), takes: bool = True) -> None:
        config = shipped()
        self.selected, self.after, self.ignore, self.takes = selected, after, list(ignore), takes
        self.page, self.opened, self.tapped = "lobby", None, []
        self.clock, self.device, self.reader, self.navigator = FakeClock(1000.0), self, self, self
        self.executor = Executor(
            config.screen,
            Viewport.of_frame(*REFERENCE),
            config.agent.taps,
            TapPolicy(config.screen),
            random.Random(3),
        )

    def boxes(self) -> list[TextBox]:
        if self.page == "unknown":
            return UNKNOWN
        if self.page == "lobby":
            return BOXES[f"lobby-team{self.selected}"]
        layout = 5 if self.selected == 5 else 3 if self.page == "list" else 1
        return BOXES[f"{self.page}-team{layout}"]

    def observe(self, tag: str = "poll"):
        return classify(self.boxes(), BLANK, self.min_confidence), SimpleNamespace(image=BLANK)

    def tap(self, x: int, y: int) -> Transport:
        hit = [b.text for b in self.boxes() if b.bounds[0] <= x <= b.bounds[2] and b.bounds[1] <= y <= b.bounds[3]]
        assert len(hit) == 1, (self.page, x, y)
        self.tapped.append(hit[0])
        if hit[0] in self.ignore:
            self.ignore.remove(hit[0])
        elif self.page == "lobby":
            assert hit[0].startswith("Team")
            self.page = "list"
        elif self.page == "list":
            self.page, self.opened = "menu", int(hit[0].split()[1])
        else:
            assert hit[0] == "Select this team"
            self.selected = self.opened if self.takes else self.selected
            self.page = self.after
        return Transport("tap", (x, y), 0.02)

    def reach(self, target: Screen, deadline) -> Observation:
        assert target == Screen.LOBBY
        self.page = "lobby"
        return self.observe()[0]


def select(game: Game, team: str) -> None:
    TeamSwitch(game, shipped().agent.timing).select(team)


def test_the_recorded_pages_classify_and_name_their_slot() -> None:
    sources = json.loads((FIXTURE / "frames.json").read_text(encoding="utf-8"))
    for name, boxes in BOXES.items():
        obs = classify(boxes, BLANK, 0.8)
        assert str(obs.screen) == sources[f"{name}.jpg"]["screen"], name
        if name.startswith("lobby"):
            assert lobby_slot(obs) == int(name[-1])


@pytest.mark.parametrize(
    ("page", "current", "wanted", "chosen"),
    [
        ("list-team5", 5, 3, 3),
        ("list-team5", 5, 1, 3),  # Team 1 is off the list: Team 3 first (Team 2 is empty)
        ("list-team3", 3, 1, 1),
        ("list-team3", 3, 5, 5),  # cut by the right edge
        ("list-team3", 1, 3, 3),
        ("list-team3", 1, 4, None),  # an empty slot
        ("list-team5", 5, 9, None),  # nothing filled on the way
    ],
)
def test_the_next_selection_on_a_recorded_list(page: str, current: int, wanted: int, chosen: int | None) -> None:
    assert next_selection(Texts(BOXES[page], 0.8), wanted, current) == chosen


@pytest.mark.parametrize("after", ["lobby", "list"])
@pytest.mark.parametrize(("start", "wanted"), [(a, b) for a in (1, 3, 5) for b in (1, 3, 5) if a != b])
def test_every_switch_between_the_teams_in_use(start: int, wanted: int, after: str) -> None:
    game = Game(start, after)
    select(game, f"Team {wanted}")
    assert (game.selected, game.page) == (wanted, "lobby")
    assert game.tapped.count("Select this team") == (2 if (start, wanted) == (5, 1) else 1)


def test_the_selected_team_needs_no_tap() -> None:
    game = Game(3)
    select(game, "Team 3")
    assert game.tapped == []


@pytest.mark.parametrize("ignored", ["Team 5", "Team 3", "Select this team"])
def test_an_ignored_tap_is_sent_once_more(ignored: str) -> None:
    game = Game(5, ignore=(ignored,))
    select(game, "Team 3")
    assert game.selected == 3 and game.tapped.count(ignored) == 2


@pytest.mark.parametrize(
    ("game", "team", "reason"),
    [
        (Game(5, after="unknown"), "Team 3", "does not know"),
        (Game(5, takes=False), "Team 3", "still shows Team 5"),
        (Game(3), "Team 4", "no filled Team 4"),
        (Game(5, ignore=("Select this team",) * 2), "Team 3", "did not reach"),
    ],
)
def test_what_cannot_be_confirmed_stops_the_run(game: Game, team: str, reason: str) -> None:
    with pytest.raises(SafetyStop, match=reason) as stop:
        select(game, team)
    assert f"{team} could not be selected" in str(stop.value)


def lobby_session(game: Game, override: str, tapped: list) -> SimpleNamespace:
    return SimpleNamespace(
        phone=game, agent=shipped(override).agent, clock=game.clock, battle=None, previous=None, team=None,
        begin_taps=0, finished=False, tap=lambda name, obs: tapped.append(name),
        state=SimpleNamespace(pending_battle=None, team_record=None, save=lambda: None, done=lambda: False),
        rec=SimpleNamespace(write_json=lambda *a: None, write_text=lambda *a: None),
    )  # fmt: skip


@pytest.fixture
def sheet_read(monkeypatch):
    """The sheet of the team the game has selected, or of the slot set in `wrong`."""
    wrong: list[int] = []

    def read(self):
        name = f"Team {wrong[0] if wrong else self.phone.selected}"
        return SimpleNamespace(team_name=name, record=dict), SimpleNamespace(name=name, record=dict)

    monkeypatch.setattr(TeamReadSession, "read", read)
    monkeypatch.setattr(handlers, "export_text", lambda team: "")
    monkeypatch.setattr(handlers, "teambuilder_team", lambda team: team)
    return wrong


def test_matchmaking_begins_only_after_the_team_is_confirmed(sheet_read) -> None:
    game, tapped = Game(5), []
    s = lobby_session(game, "run.team=Team 1", tapped)
    handlers.on_lobby(s, game.observe()[0])
    assert s.team.name == "Team 1" and tapped == []
    handlers.on_lobby(s, game.observe()[0])
    assert tapped == ["begin_matchmaking"]
    game.selected = 5  # changed by hand during the run
    handlers.on_lobby(s, game.observe()[0])
    assert game.selected == 1 and tapped == ["begin_matchmaking"]


def test_no_matchmaking_when_the_switch_or_the_sheet_fails(sheet_read) -> None:
    tapped: list = []
    game = Game(5, after="unknown")
    with pytest.raises(SafetyStop):
        handlers.on_lobby(lobby_session(game, "run.team=Team 1", tapped), game.observe()[0])
    sheet_read.append(6)
    game = Game(5)
    with pytest.raises(SafetyStop, match="sheet read is Team 6's"):
        handlers.on_lobby(lobby_session(game, "run.team=Team 3", tapped), game.observe()[0])
    assert tapped == []


def test_an_empty_setting_leaves_the_selection_alone(sheet_read) -> None:
    game = Game(5)
    s = lobby_session(game, "run.team=", [])
    handlers.on_lobby(s, game.observe()[0])
    assert s.team.name == "Team 5" and game.tapped == []


def test_the_setting_takes_a_slot_or_nothing() -> None:
    assert shipped("run.team=Team 3").agent.run.team == "Team 3"
    assert shipped("run.team=team 3").agent.run.team == "Team 3"
    assert shipped("run.team=").agent.run.team is None
    for bad in ("Rain", "3", "Team"):
        with pytest.raises(ConfigError, match="run.team"):
            shipped(f"run.team={bad}")


@pytest.mark.parametrize("screen", [Screen.OPTIONS, Screen.MATCHMAKING, Screen.REWARDS])
def test_a_start_past_the_lobby_stops_without_a_tap(screen: Screen, tmp_path, monkeypatch) -> None:
    played = run_script(shipped("run.team=Team 3"), [Step(screen)], tmp_path, monkeypatch)
    assert played.ending == "safety_stop" and played.device.taps == []


def test_continue_battling_waits_for_the_team() -> None:
    s = SimpleNamespace(agent=shipped("run.team=Team 3").agent, team=SimpleNamespace(name="Team 5"))
    with pytest.raises(SafetyStop, match="Team 3"):
        team_switch.check_continue(s)
    s.team.name = "Team 3"
    team_switch.check_continue(s)


def test_a_confirmed_team_plays_as_before(tmp_path, monkeypatch) -> None:
    steps = lobby_to_team_select() + turn() + end_of_battle("win")
    played = run_script(shipped("run.team=Team 1"), steps, tmp_path, monkeypatch)
    assert played.ending == "completed" and played.device.rejected == []

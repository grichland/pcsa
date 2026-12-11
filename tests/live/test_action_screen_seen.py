"""The decision's taps go to an action screen that was seen, not to one taken for granted (run 20261207-211628-run
battle 1). Turn 11: the log panel went away by itself, a party-layout "Battle Info" surface came up (read as a
replacement screen), and Fight and two row taps went out unseen. Turn 12: the look's Back tap was not checked, and a
Pokemon tap sent into a turn that was already resolving was reported as a party screen that stayed up."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from pcsa.common import log
from pcsa.common.config import Config
from pcsa.common.types import MoveInfo, Observation, PartyMember, Screen
from pcsa.decide.api import Order
from pcsa.live.fake import Step
from pcsa.live.midturn import Message
from pcsa.live.session import Session
from tests.live.test_turn import ACTION, START, Choose, action_obs
from tests.live.turn_rig import Rig

MOVES = tuple(MoveInfo(k, n, (10, 10)) for k, n in enumerate(("Ice Shard", "Earthquake", "Icicle Spear", "Endeavor")))
PARTY = (PartyMember(0, "Mamoswine", (195, 195)), PartyMember(1, "Garchomp", (180, 180)),
         PartyMember(2, "Golisopod", (160, 160)))  # fmt: skip
SURFACE = {"party": PARTY, "no_back": True}  # visit11-2: party rows, a Battle Info button, no Back


@pytest.fixture
def events(monkeypatch) -> list[tuple[str, dict]]:
    seen: list[tuple[str, dict]] = []
    monkeypatch.setattr(log, "event", lambda name, **data: seen.append((name, data)))
    monkeypatch.setattr(log, "warning", lambda name, **data: seen.append((name, data)))
    return seen


@pytest.fixture
def rigs():
    made = []
    yield made
    for rig in made:
        rig.close()


def panel_gone(config: Config, tmp_path: Path, rigs, steps: list[Step]) -> Rig:
    """A turn whose log visit read its rows and then ended on captures without the panel, no Back tap sent."""
    rig = Rig(config, tmp_path, steps, [START], Choose(Order.move(1)), move_peek="when_needed")
    rigs.append(rig)
    collect = rig.pipeline.logs.collect_log

    def gone(b, visit, deadline):
        info = collect(b, visit, deadline)
        info.stop_reason, info.left_open = "panel_not_open", None
        return info

    rig.pipeline.logs.collect_log = gone  # type: ignore[method-assign]
    return rig


def named(events, name: str) -> list[dict]:
    return [data for seen, data in events if seen == name]


def test_after_a_panel_that_went_away_the_taps_wait_for_the_action_screen(
    config: Config, tmp_path: Path, rigs, events
) -> None:
    steps = [Step(Screen.FORCED, SURFACE, note="Battle Info", after_s=2.5), ACTION]
    rig = panel_gone(config, tmp_path, rigs, steps)
    rig.pipeline.action(rig.battle, action_obs(), rig.clock.now())
    assert [index for index, _ in rig.device.taps] == [1, 1, 1]  # nothing was tapped on the surface
    assert rig.taps() == ["fight", "move_rows1", "move_rows1"] and rig.device.rejected == []
    seen = [(d["shown"], d["reached"]) for d in named(events, "back_to_action")]
    assert seen[0] == ("forced", False) and seen[-1] == ("action", True)
    assert named(events, "peek_skipped") and not named(events, "blind_taps")  # no Fight tap for the look either
    assert rig.battle.last_action["delivered"] is True and not named(events, "tap_not_confirmed")
    assert rig.records()[0]["peek"] == "log_stop_panel_not_open"


def test_a_surface_that_stays_is_tapped_only_in_the_last_seconds(
    config: Config, tmp_path: Path, rigs, events
) -> None:
    rig = panel_gone(config, tmp_path, rigs, [Step(Screen.FORCED, SURFACE, note="Battle Info")])
    began = rig.clock.now()
    rig.pipeline.action(rig.battle, action_obs(), began)
    assert named(events, "blind_taps") == [{"battle": 1, "shown": "forced"}]
    tapped = [tap["at"] - began for data in named(events, "taps") for tap in data["taps"]]
    reserve = config.agent.degrade.tap_reserve_s
    assert len(tapped) == 3 and 40.0 - reserve - 2.0 - 1.0 <= tapped[0] and tapped[-1] <= 40.0
    assert rig.battle.last_action["delivered"] is False
    assert [d["why"] for d in named(events, "tap_not_confirmed")] == ["the action screen was not shown"]


def test_a_turn_already_resolving_gets_no_taps(config: Config, tmp_path: Path, rigs, events) -> None:
    steps = [Step(Screen.FORCED, SURFACE, note="Battle Info", after_s=1.5), Step(Screen.WAIT, note="battle message")]
    rig = panel_gone(config, tmp_path, rigs, steps)
    rig.pipeline.action(rig.battle, action_obs(), rig.clock.now())
    assert rig.taps() == [] and not named(events, "taps") and not named(events, "blind_taps")
    assert [d["before"] for d in named(events, "turn_already_resolving")] == ["the decision's taps"]
    why = "the turn was already resolving before the decision's taps"
    assert [d["why"] for d in named(events, "tap_not_confirmed")] == [why]
    assert rig.battle.actions[1][0].endswith(f"[not taken: {why}]") and rig.battle.visible_order == [0, 1, 2]


def read_at_the_log(rig: Rig, text: str, after_s: float) -> None:
    """The mid-turn reader reads `text` off a frame taken `after_s` after the end of a log visit of 5 s (before it:
    negative)."""
    collect = rig.pipeline.logs.collect_log

    def collected(b, visit, deadline):
        rig.clock.sleep(5.0)
        info = collect(b, visit, deadline)
        rig.pipeline.midturn.messages.append(Message(rig.clock.now() + after_s, text, 0.98))
        return info

    rig.pipeline.logs.collect_log = collected  # type: ignore[method-assign]


def test_a_battle_message_read_since_the_log_visit_holds_the_taps(config: Config, tmp_path: Path, rigs, events) -> None:
    rig = panel_gone(config, tmp_path, rigs, [Step(Screen.TRANSITION)])
    read_at_the_log(rig, "Mamoswine, come back!", 0.01)
    rig.pipeline.action(rig.battle, action_obs(), rig.clock.now())
    assert rig.taps() == [] and len(named(events, "turn_already_resolving")) == 1
    assert rig.pipeline.submitted_at == rig.pipeline.log_at > rig.pipeline.turn_at  # the play is read from here on
    assert [m.text for m in rig.pipeline.midturn.since(rig.pipeline.submitted_at)] == ["Mamoswine, come back!"]


def test_a_log_row_read_off_our_open_panel_is_not_the_turn_playing(
    config: Config, tmp_path: Path, rigs, events
) -> None:
    """Run 20261207-102628-run 16:08:56.566: "Go! Golisopod!", a row of an earlier turn, read off the log panel 0.14 s
    before the visit's close. With one reading after the look's Back that is not yet the action screen, the turn got
    no taps and was booked as already resolving."""
    steps = [
        Step(Screen.ACTION, accept=("fight",)),
        Step(Screen.MOVES, {"moves": MOVES, "mega_available": False}, accept=("move_back",)),
        Step(Screen.TRANSITION, after_s=6.0, note="one sparse frame after Back, the log visit's 5 s included"),
        ACTION,
    ]
    rig = Rig(config, tmp_path, steps, [START], Choose(Order.move(1)), move_peek="always")
    rigs.append(rig)
    read_at_the_log(rig, "Go! Golisopod!", -0.14)
    began = rig.clock.now()
    rig.pipeline.action(rig.battle, action_obs(), began)
    assert began < rig.pipeline.midturn.messages[0].at < rig.pipeline.log_at  # since the action screen, in the visit
    assert not named(events, "turn_already_resolving") and not named(events, "blind_taps")
    assert [(d["shown"], d["reached"]) for d in named(events, "back_to_action")] == [
        ("transition", False),
        ("action", True),
    ]
    assert rig.taps()[:3] == ["fight", "move_back", "fight"] and len(rig.taps()) == 5  # then the row, twice
    assert rig.device.rejected == [] and len(named(events, "taps")) == 3
    assert rig.battle.last_action["delivered"] is True and "not taken" not in rig.battle.actions[1][0]


def test_a_log_row_is_no_sign_of_play_for_the_pokemon_tap_either(config: Config, tmp_path: Path, rigs, events) -> None:
    """party_switch._opened asks the same question while the party menu is on its way."""
    steps = [Step(Screen.ACTION, accept=("pokemon",)), Step(Screen.TRANSITION)]
    rig = Rig(config, tmp_path, steps, [START], Choose(Order.switch("Garchomp")), move_peek="when_needed",
              party_settle_s=0.9)  # fmt: skip
    rigs.append(rig)
    read_at_the_log(rig, "It's super effective!", -0.14)
    rig.pipeline.action(rig.battle, action_obs(), rig.clock.now())
    assert named(events, "party_not_settled") and not named(events, "turn_already_resolving")
    assert rig.battle.actions[1][0].endswith("[not taken: the party screen stayed up]")


def test_a_log_visit_that_closed_its_panel_needs_no_extra_look(config: Config, tmp_path: Path, rigs, events) -> None:
    rig = Rig(config, tmp_path, [ACTION], [START], Choose(Order.move(1)), move_peek="when_needed")
    rigs.append(rig)
    rig.pipeline.action(rig.battle, action_obs(), rig.clock.now())
    assert rig.taps() == ["fight", "move_rows1", "move_rows1"] and not named(events, "back_to_action")


def test_the_looks_back_tap_is_checked_before_the_decisions_taps(
    config: Config, tmp_path: Path, rigs, events
) -> None:
    """A Back tap that did not close the move list: the Pokemon tap would have landed on the list."""
    listed = {"moves": MOVES, "mega_available": False}
    steps = [
        Step(Screen.ACTION, accept=("fight",)),
        Step(Screen.MOVES, listed, accept=("move_back",), note="Back ignored"),
        Step(Screen.MOVES, listed, accept=("move_back",)),
        Step(Screen.ACTION, accept=("pokemon",)),
        Step(Screen.PARTY, {"party": PARTY}, accept=("party_rows", "switch_in"), advance_on=("switch_in",)),
        Step(Screen.WAIT),
    ]
    rig = Rig(config, tmp_path, steps, [START], Choose(Order.switch("Garchomp")), move_peek="always")
    rigs.append(rig)
    rig.pipeline.action(rig.battle, action_obs(), rig.clock.now())
    assert [d["shown"] for d in named(events, "back_to_action")] == ["moves"]
    assert named(events, "back_to_action")[0]["reached"] is True
    assert rig.device.taps[:4] == [(0, "fight"), (1, "move_back"), (2, "move_back"), (3, "pokemon")]
    assert rig.taps()[4:] == ["party_rows1", "party_rows1", "switch_in"] and rig.device.rejected == []
    assert rig.battle.visible_order[0] == 1 and rig.battle.last_action["delivered"] is True


def test_a_back_tap_that_worked_costs_one_look(config: Config, tmp_path: Path, rigs, events) -> None:
    steps = [
        Step(Screen.ACTION, accept=("fight",)),
        Step(Screen.MOVES, {"moves": MOVES}, accept=("move_back",)),
        ACTION,
    ]
    rig = Rig(config, tmp_path, steps, [START], Choose(Order.move(1)), move_peek="always")
    rigs.append(rig)
    rig.pipeline.action(rig.battle, action_obs(), rig.clock.now())
    assert [(d["shown"], d["reached"]) for d in named(events, "back_to_action")] == [("action", True)]
    assert rig.taps()[:3] == ["fight", "move_back", "fight"] and len(rig.taps()) == 5  # then the row, twice
    assert rig.device.rejected == []


def test_a_pokemon_tap_into_a_resolving_turn_is_reported_as_such(
    config: Config, tmp_path: Path, rigs, events
) -> None:
    """Turn 12, frames 00150-00153: wait (battle message), transition, wait, transition after the Pokemon tap; the
    party menu never opened, and the record said "the party screen stayed up"."""
    steps = [
        Step(Screen.ACTION, accept=("pokemon",)),
        Step(Screen.WAIT, note="battle message", after_s=0.5),
        Step(Screen.TRANSITION, after_s=0.5),
        Step(Screen.WAIT, note="battle message", after_s=0.5),
        Step(Screen.TRANSITION),
    ]
    rig = Rig(config, tmp_path, steps, [START], Choose(Order.switch("Golisopod")), move_peek="when_needed",
              party_settle_s=0.9)  # fmt: skip
    rig.pipeline.action(rig.battle, action_obs(), rig.clock.now())
    why = "the turn was already resolving before the Pokemon tap"
    assert rig.taps() == ["pokemon"] and rig.battle.visible_order == [0, 1, 2]
    assert [(d["before"], d["screen"]) for d in named(events, "turn_already_resolving")] == [
        ("the Pokemon tap", "transition")
    ]
    assert not named(events, "party_not_settled")
    assert [d["why"] for d in named(events, "tap_not_confirmed")] == [why]
    assert rig.battle.actions[1][0].endswith(f"[not taken: {why}]")


def test_a_party_menu_that_never_settles_is_still_a_party_screen_that_stayed_up(
    config: Config, tmp_path: Path, rigs, events
) -> None:
    steps = [Step(Screen.ACTION, accept=("pokemon",)), Step(Screen.FORCED, {"party": PARTY})]
    rig = Rig(config, tmp_path, steps, [START], Choose(Order.switch("Garchomp")), move_peek="when_needed",
              party_settle_s=0.9)  # fmt: skip
    rig.pipeline.action(rig.battle, action_obs(), rig.clock.now())
    assert named(events, "party_not_settled") and not named(events, "turn_already_resolving")
    assert rig.battle.actions[1][0].endswith("[not taken: the party screen stayed up]")


class Reader:
    def __init__(self, *at: float) -> None:
        self.messages = [Message(t, "Dragonite used Extreme Speed!", 0.99) for t in at]

    def since(self, at: float) -> list[Message]:
        return [m for m in self.messages if m.at > at]


def repeated(previous: Screen | None, turns) -> bool:
    obs = Observation(previous, (2340, 1080)) if previous is not None else None
    return Session.action_repeated(SimpleNamespace(previous=obs, turns=turns))  # type: ignore[arg-type]


def test_two_action_polls_with_a_turn_played_between_them_are_no_retry() -> None:
    """Polls 00135 and 00136: the action screen twice in a row, turn 10's three messages read between them while the
    pipeline waited after its taps."""
    played = SimpleNamespace(midturn=Reader(11.6, 16.4, 18.2), submitted_at=10.3)
    assert not repeated(Screen.ACTION, played)
    assert repeated(Screen.ACTION, SimpleNamespace(midturn=Reader(), submitted_at=10.3))  # nothing played: a retry
    assert repeated(Screen.ACTION, SimpleNamespace(midturn=Reader(9.0), submitted_at=10.3))  # read before our taps
    assert repeated(Screen.ACTION, SimpleNamespace())  # no reader to ask: as before
    assert not repeated(Screen.WAIT, played) and not repeated(None, played)

"""Run 20261207-211628-run battle 1 turn 11, replayed from its events.jsonl and frame 00147-poll-forced: the game
switched Dragonite out for Golisopod (pcsa had ordered a move), Golisopod's Emergency Exit asked for a replacement,
and pcsa, holding Dragonite to be on the field, offered Golisopod alone, overruled CG's Dragonite and tapped
Golisopod: "Golisopod is already battling!". The turn's battle messages named the member on the field all along."""

from __future__ import annotations

from pathlib import Path

import pytest

from pcsa.battle.teams import Team
from pcsa.common import log
from pcsa.common.config import Config
from pcsa.common.types import Observation, PartyMember, Screen
from pcsa.decide.api import Answer, Order
from pcsa.decide.builtin import FirstPlayer
from pcsa.live.fake import Step
from pcsa.live.midturn import Message
from pcsa.live.turn_sync import already_battling, book_entry_read
from pcsa.phone.log_merge import BattleLog
from pcsa.run.battle_state import BattleRecord
from tests.live.turn_rig import Rig, member

TEAM = Team(
    "incident",
    (
        member(0, "Dragonite", "Weakness Policy", "Multiscale", ("Ice Spinner", "Thunder Punch", "Earthquake",
                                                                  "Extreme Speed")),
        member(1, "Archaludon", "Sitrus Berry", "Stamina", ("Draco Meteor", "Stealth Rock", "Thunderbolt",
                                                            "Flash Cannon")),
        member(2, "Golisopod", "Golisopite", "Emergency Exit", ("Leech Life", "Sucker Punch", "Close Combat",
                                                                "Iron Head")),
        member(3, "Basculegion", "Choice Scarf", "Adaptability", ("Last Respects", "Wave Crash", "Aqua Jet",
                                                                  "Flip Turn")),
        member(4, "Mimikyu", "Life Orb", "Disguise", ("Play Rough", "Shadow Claw", "Shadow Sneak", "Wood Hammer")),
        member(5, "Cinderace", "Focus Sash", "Libero", ("Pyro Ball", "High Jump Kick", "Gunk Shot", "U-turn")),
    ),
)  # fmt: skip
PREVIEW = tuple(
    {"top": [[n, 0.9]], "species": [[n, 0.9]]}
    for n in ("Metagross", "Hydreigon", "Skeledirge", "Venusaur", "Gyarados", "Archaludon")
)
# Frame 00147-poll-forced: the rows as the replacement screen listed them (the member on the field was not first).
ROWS_00147 = (
    PartyMember(0, "Dragonite", (116, 197)),
    PartyMember(1, "Archaludon", (0, 197), fainted=True),
    PartyMember(2, "Golisopod", (10, 182)),
)
# events.jsonl, mid_turn_messages at 02:24:55.413 (as read: "harshlyfell" is the reader's).
MESSAGES = (
    "Dragonite, come back!",
    "Go! Golisopod!",
    "Pointed stones dug into Golisopod!",
    "The opposing Hydreigon used Draco Meteor!",
    "The opposing Hydreigon's Sp. Atk harshlyfell!",
)
REFUSAL = "Golisopod is alreadbattling!"  # midturn_message at 02:24:56.655
TURN_10 = {10: ["U- sent out Hydreigon!", "Go! Dragonite!", "Move: Dragonite used Extreme Speed!"]}
ACTION = Step(Screen.ACTION, {"active_name": "Dragonite", "move_time": 42}, accept=("fight", "move_rows"),
              advance_on=())  # fmt: skip
FORCED = Step(Screen.FORCED, {"party": ROWS_00147, "focused_row": 0}, accept=("party_rows", "switch_in"),
              advance_on=())  # fmt: skip
OBS = Observation(Screen.FORCED, (2340, 1080), fields={"party": ROWS_00147, "focused_row": 0})


class CG(FirstPlayer):
    """Extreme Speed on the action screen, Dragonite at the replacement: what Champions Gym answered."""

    name = "cg"

    def __init__(self) -> None:
        self.seen: list = []

    def choose_move(self, request):
        self.seen.append(request)
        if request.offer.forced:
            return Answer(Order.switch("Dragonite"), {"cg": {"legal": [8], "action": 8}})
        return Answer(Order.move(3), {"cg": {"legal": [0, 1, 2, 3, 10], "action": 3}})


@pytest.fixture
def events(monkeypatch) -> list[tuple[str, dict]]:
    seen: list[tuple[str, dict]] = []
    for level in ("event", "warning", "error"):
        monkeypatch.setattr(log, level, lambda name, _level=level, **data: seen.append((name, {**data, "_": _level})))
    return seen


@pytest.fixture
def rig(config: Config, tmp_path: Path):
    """The state before decision 12: Extreme Speed chosen in turn 11, visible order Dragonite, Archaludon,
    Golisopod."""
    made = Rig(config, tmp_path, [ACTION, FORCED], [TURN_10], CG(), move_peek="when_needed")
    made.pipeline.team = TEAM
    made.battle = BattleRecord(
        1, "b-1", TEAM.names, BattleLog("b-1"), requested=[0, 1, 2], team_submitted=True, opponent_preview=PREVIEW
    )
    made.battle.fainted.add(1)
    made.pipeline.action(made.battle, Observation(Screen.ACTION, (2340, 1080), fields=dict(ACTION.fields)), 1000.0)
    assert made.battle.visible_order == [0, 1, 2] and made.battle.current_turn() == 11
    assert made.battle.last_action["kind"] == "move"
    made.device.index = 1
    yield made
    made.close()


def read(rig: Rig, *texts: str) -> None:
    """Battle messages the reader took off the stream after our last taps."""
    at = max(rig.pipeline.submitted_at, rig.clock.now())
    rig.pipeline.midturn.messages.extend(Message(at + 1 + i, text, 0.98) for i, text in enumerate(texts))


def names(events, name: str) -> list[dict]:
    return [data for seen, data in events if seen == name]


def test_the_replacement_after_a_switch_pcsa_did_not_order_offers_dragonite(rig: Rig, events) -> None:
    read(rig, *MESSAGES)
    b = rig.battle
    rig.pipeline.forced(b, OBS, previous_forced=False)
    record = rig.records()[-1]
    offer = record["offer"]
    assert (offer["forced"], offer["leaving"]) == ("pivot", "Golisopod")
    assert offer["switches"] == [{"name": "Dragonite", "hp": [116, 197]}]
    assert (record["degrade"], record["order"]) == ("player", "/choose switch Dragonite")  # CG's answer stands
    assert record["dropped"] == [] and "conflict" not in record
    assert not names(events, "player_overruled") and not names(events, "pivot_overrule")
    assert [(d["booked"], d["entered"]) for d in names(events, "unbooked_switch")] == [("Dragonite", "Golisopod")]
    assert rig.taps()[-2:] == ["party_rows0", "switch_in"]  # the focused first row: one tap, then Switch In
    assert b.names[b.visible_order[0]] == "Dragonite" and b.actions[11][-1] == "forced replacement: sent in Dragonite"
    assert record["live"]["played"] == {"kind": "switch", "mon": "dragonite"}


def test_a_refused_member_is_not_booked_and_the_next_reading_decides_again(rig: Rig, events) -> None:
    """The safety net, with the "Go! Golisopod!" lost by the reader: the wrong offer goes out as on 8 Dec, the
    overrule is an ERROR with both sides, and the game's refusal undoes the booking."""
    read(rig, "Dragonite, come back!", "Pointed stones dug into Golisopod!")
    b, taps = rig.battle, rig.device.tap

    def refusing(x: int, y: int):
        if not any("battling" in m.text for m in rig.pipeline.midturn.messages):
            rig.pipeline.midturn.messages.append(Message(rig.clock.now() + 0.2, REFUSAL, 0.959))
        return taps(x, y)

    rig.device.tap = refusing  # type: ignore[method-assign]
    before = rig.clock.now()
    rig.pipeline.forced(b, OBS, previous_forced=False)
    first = rig.records()[-1]
    assert first["offer"]["leaving"] == "Dragonite" and first["order"] == "/choose switch Golisopod"
    conflict = first["conflict"]
    assert conflict["player_answer"] == ["/choose switch Dragonite"] and conflict["player_legal"] == [8]
    assert conflict["offer"] == ["/choose switch Golisopod"] and conflict["leaving"] == "Dragonite"
    assert conflict["screen_messages"] == ["Dragonite, come back!", "Pointed stones dug into Golisopod!"]
    overrule = names(events, "pivot_overrule")
    assert len(overrule) == 1 and overrule[0]["_"] == "error" and overrule[0]["tapped"] == "/choose switch Golisopod"
    assert [d["member"] for d in names(events, "replacement_refused")] == ["Golisopod"]
    assert not any("sent in" in action for action in b.actions.get(11, []))  # not booked as sent in
    assert b.names[b.visible_order[0]] == "Golisopod" and "swapped" not in b.forced_choice
    entry = b.live_history[-1]
    assert "played" not in entry and entry["fallback"]["reason"] == "tap not confirmed"  # CG is told no `played`
    assert rig.clock.now() - before < 5.0  # no ten-second wait: the screen is still up
    rig.pipeline.forced(b, OBS, previous_forced=True)
    second = rig.records()[-1]
    assert second["attempt"] == 2 and second["offer"]["leaving"] == "Golisopod"
    assert [s["name"] for s in second["offer"]["switches"]] == ["Dragonite"]
    assert (second["degrade"], second["order"]) == ("player", "/choose switch Dragonite")
    assert b.actions[11][-1] == "forced replacement: sent in Dragonite" and b.names[b.visible_order[0]] == "Dragonite"


def test_an_ordinary_emergency_exit_is_offered_as_before(rig: Rig, events) -> None:
    """Golisopod is the booked active (a switch pcsa ordered and booked): its own "Go!" changes nothing."""
    b = rig.battle
    b.record_switch(2)
    read(rig, "Dragonite, come back!", "Go! Golisopod!", "The opposing Hydreigon used Draco Meteor!")
    rig.pipeline.forced(b, OBS, previous_forced=False)
    record = rig.records()[-1]
    assert (record["offer"]["forced"], record["offer"]["leaving"]) == ("pivot", "Golisopod")
    assert [s["name"] for s in record["offer"]["switches"]] == ["Dragonite"] and record["degrade"] == "player"
    assert not names(events, "unbooked_switch")


def test_a_faint_replacement_is_offered_as_before(rig: Rig, events) -> None:
    rows = (PartyMember(0, "Dragonite", (0, 197), fainted=True), ROWS_00147[1], ROWS_00147[2])
    read(rig, "The opposing Hydreigon used Draco Meteor!", "Dragonite fainted!")
    rig.device.steps[1] = Step(Screen.FORCED, {"party": rows}, accept=("party_rows", "switch_in"), advance_on=())
    rig.pipeline.forced(rig.battle, Observation(Screen.FORCED, (2340, 1080), fields={"party": rows}), False)
    record = rig.records()[-1]
    assert (record["offer"]["forced"], record["offer"]["leaving"], record["pivot"]) == ("faint", None, False)
    assert [s["name"] for s in record["offer"]["switches"]] == ["Golisopod"]
    assert not names(events, "unbooked_switch") and not names(events, "replacement_refused")


def battle(order: list[int]) -> BattleRecord:
    return BattleRecord(1, "b", TEAM.names, BattleLog("b"), requested=[0, 1, 2], visible_order=list(order))


def test_only_an_entry_that_is_neither_booked_nor_our_answer_is_booked() -> None:
    b = battle([0, 1, 2])
    assert not book_entry_read(b, ["Dragonite used Extreme Speed!"], ())
    assert not book_entry_read(b, ["Go! Dragonite!"], ())  # the booked active
    assert not book_entry_read(b, ["Go! Golisopod!"], ("Golisopod",)) and b.visible_order == [0, 1, 2]  # our answer
    assert not book_entry_read(b, ["Skarner sent out Golisopod!", "Go! Tyranitar!"], ())  # theirs; not on our team
    assert book_entry_read(b, ["Go! Archaludon!", "Archaludon, come back!", "Go!Golisopod!"], ())  # the last one
    assert b.visible_order == [2, 1, 0]


@pytest.mark.parametrize(
    "text", [REFUSAL, "Golisopod is already battling!", "Golisopodis alreadybattling!", "Mr. Rime is alreadybattling"]
)
def test_the_refusal_is_matched_as_the_reader_gives_it(text: str) -> None:
    assert already_battling(["Go! Dragonite!", text]) == text


def test_other_messages_are_no_refusal() -> None:
    assert already_battling(["Go! Golisopod!", "Golisopod is battling hard!", "It's already over!"]) is None

"""The battle's growing LIVE event list from a BattleLog: turns, rows once each, gaps, unread rows, rebuilds."""

from __future__ import annotations

from dataclasses import replace

from pcsa.decide.api import Hints, MoveOffer, Offer, Order, OwnTeam, Request
from pcsa.decide.runner import Decision
from pcsa.events.live_check import message_problems, problems
from pcsa.events.live_ids import VERSION
from pcsa.live.battle_events import BattleEvents, preview_ids, set_of
from pcsa.live.decision_record import decision_request, history_entry, live_messages, with_screen
from pcsa.phone.log_merge import BattleLog
from pcsa.run.battle_state import BattleRecord
from tests.live.turn_rig import PREVIEW, TEAM


def battle() -> BattleRecord:
    return BattleRecord(1, "b-1", TEAM.names, BattleLog("b-1"), requested=[4, 1, 2], opponent_preview=PREVIEW)


def read(b: BattleRecord, turn: int, rows: list[str], warnings=(), sides=None) -> None:
    b.log.turns.setdefault(turn, []).extend(rows)
    b.log.row_notes[turn] = [(None, s, ()) for s in (sides or [None] * len(b.log.turns[turn]))]
    b.log.visits.append({"visit": len(b.log.visits) + 1, "turn": turn, "appended": len(rows),
                         "warnings": list(warnings)})  # fmt: skip


def test_battle_start_sets_and_preview() -> None:
    events = BattleEvents("b-1", TEAM, PREVIEW)
    start = events.all()[0]
    assert start["type"] == "battle_start" and start["opp_preview"] == ["glimmora", "lucario", "garchomp"]
    assert start["own_team"][4] == set_of(TEAM.members[4])
    assert start["own_team"][4]["moves"] == ["iceshard", "earthquake", "iciclespear", "endeavor"]
    assert start["own_team"][4]["item"] == "focussash" and "points" not in start["own_team"][4]
    assert preview_ids([{"top": []}]) == (None,)


def test_rows_once_each_turns_and_a_gap_for_a_turn_never_read() -> None:
    b, events = battle(), BattleEvents("b-1", TEAM, PREVIEW)
    read(b, 1, ["Go! Mamoswine!", "U- sent out Glimmora!"])
    assert [e["k"] for e in events.update(b)] == ["turn", "enter", "enter"]
    assert events.update(b) == []
    events.to_turn(2, b)
    read(b, 1, ["Move: Mamoswine used Earthquake!"])
    read(b, 3, ["Move: Mamoswine used Ice Shard!"])
    new = events.update(b)
    assert [e["k"] for e in new] == ["move", "gap", "turn", "move"]  # turn 1's last row late; turn 2 never read
    assert new[1] == {"k": "gap", "what": "turn", "n": 2}
    assert events.late_rows == 1 and events.quality(b) == "gaps"
    assert [r.row_id for r in events.rows(b)] == ["1-0", "1-1", "1-2", "3-0"]
    assert events.rows(b)[2].kind == "move"
    assert not [p for e in events.events for p in problems(e)]


def test_visit_warnings_become_gaps_after_their_turn() -> None:
    b, events = battle(), BattleEvents("b-1", TEAM, PREVIEW)
    read(b, 1, ["Go! Mamoswine!"], warnings=["start of log is not captured"])
    assert events.update(b) == [{"k": "turn", "n": 1}, {"k": "gap", "what": "rows", "n": 1},
                                {"k": "enter", "side": "own", "mon": "mamoswine"}]  # fmt: skip


def test_pill_side_and_unread_rows() -> None:
    b, events = battle(), BattleEvents("b-1", TEAM, PREVIEW)
    read(b, 1, ["Go! Mamoswine!", "Held Item: Glimmora’s Focus Sash", "Until Battle Ends"],
         sides=[None, "opp", None])  # fmt: skip
    new = events.update(b)
    assert new[2] == {"k": "item", "side": "opp", "mon": "glimmora", "item": "focussash", "what": "activated"}
    assert new[3] == {"k": "unread", "text": "Until Battle Ends"}


def test_a_rebuild_gives_the_same_rows() -> None:
    b, first = battle(), BattleEvents("b-1", TEAM, PREVIEW)
    read(b, 1, ["Go! Mamoswine!"])
    read(b, 2, ["Move: Mamoswine used Earthquake!"])
    first.update(b)
    again = BattleEvents("b-1", TEAM, PREVIEW)
    again.update(b)
    assert again.all() == first.all()
    first.refused({"kind": "move", "move": "earthquake", "mega": False})
    first.end("win")
    assert [e["k"] for e in first.events[-2:]] == ["refused", "end"]


def request(events: BattleEvents, seq: int, read: bool = False) -> Request:
    offer = Offer((MoveOffer(0, "earthquake"), MoveOffer(1, "iceshard")), read, (), None)
    return Request("b-1", seq, (), "full", OwnTeam("", ()), (), offer, Hints(), 0.0, events.all())


def test_live_request_refused_retry_and_fallback() -> None:
    b, events = battle(), BattleEvents("b-1", TEAM, PREVIEW)
    b.battle_id = "b-live"
    read(b, 1, ["Go! Mamoswine!"])
    events.update(b)
    player = Decision(1, Order.move(0), "/choose move earthquake", "player", "")
    first = live_messages("action", request(events, 1), player, events.converter)
    assert first == {"decision_request": {"v": VERSION, "battle": "b-1", "type": "decision_request", "seq": 1,
                                          "kind": "turn"},
                     "played": {"kind": "move", "move": "earthquake", "mega": False}}  # fmt: skip
    refused = {"kind": "move", "move": "earthquake", "mega": False}
    events.refused(refused)
    second_request = request(events, 2, read=True)
    second_request = replace(second_request, live=decision_request(second_request, "action", refused=refused,
                                                                   retry=True))  # fmt: skip
    second = live_messages("action", second_request, player, events.converter)
    assert second["decision_request"]["refused"] == {"order": refused} and "retry" not in second["decision_request"]
    assert second["decision_request"]["screen_offer"] == {"moves": ["earthquake", "iceshard"]}
    builtin = Decision(3, Order.switch("Garchomp"), "/choose switch Garchomp", "builtin", "no answer")
    third_request = request(events, 3)
    third_request = replace(third_request, live=decision_request(third_request, "forced", retry=True))
    third = live_messages("forced", third_request, builtin, events.converter)
    assert third["decision_request"]["retry"] is True and "refused" not in third["decision_request"]
    assert third["decision_request"]["kind"] == "replace"
    assert third["fallback"] == {
        "seq": 3,
        "order": {"kind": "switch", "mon": "garchomp"},
        "reason": "builtin: no answer",
    }
    for live in (first, second, third):
        assert message_problems(live["decision_request"]) == []
    fallback = {"v": VERSION, "battle": "b-1", "type": "events", "events": [], "fallback": third["fallback"]}
    assert message_problems(fallback) == []
    record = {"live": third}
    assert history_entry(record, third_request, builtin) == {"events": len(third_request.events), **third}
    automatic = Decision(4, Order.move(0), "/choose move struggle", "automatic", "automatic turn")
    assert history_entry({"live": first}, request(events, 4), automatic) is None
    assert "played" not in live_messages("action", request(events, 4), automatic, events.converter)
    assert third["played"] == third["fallback"]["order"]
    unnamed = replace(request(events, 5), offer=Offer((MoveOffer(0, None),), False, (), None))
    blind = Decision(5, Order.move(0), "/choose move 1", "screen", "late")
    fifth = live_messages("action", unnamed, blind, events.converter)
    assert fifth["fallback"] == {"seq": 5, "reason": "screen: late"}  # no order: the row had no id
    assert message_problems({**fallback, "fallback": fifth["fallback"]}) == []


def test_an_opposing_switch_the_read_lost_is_sent_as_an_enter() -> None:
    b, events = battle(), BattleEvents("b-1", TEAM, PREVIEW)
    read(b, 1, ["Go! Mamoswine!", "U- sent out Glimmora!"])
    events.update(b)
    read(b, 2, ["HP Lost: Garchomp’s HP: 100% → 82%"], warnings=["start of log is not captured"])
    new = events.update(b)
    assert [e["k"] for e in new] == ["turn", "gap", "enter", "hp"]
    assert new[2] == {"k": "enter", "side": "opp", "mon": "garchomp"} and events.opp.inferred == 1
    read(b, 2, ["HP Lost: Garchomp’s HP: 82% → 72%"])
    assert [e["k"] for e in events.update(b)] == ["hp"]  # already on the field
    read(b, 1, ["HP Lost: Glimmora’s HP: 100% → 95%"])
    assert [e["k"] for e in events.update(b)] == ["hp"] and events.opp.active == "garchomp"  # an older turn's row
    assert not [p for e in events.events for p in problems(e)]


def test_our_active_and_mega_come_from_the_screen_when_the_read_lost_them() -> None:
    b, events = battle(), BattleEvents("b-1", TEAM, PREVIEW)
    read(b, 1, ["Go! Mamoswine!", "U- sent out Glimmora!"])
    events.update(b)
    assert events.own_active() == "mamoswine" and events.screen_shows("mamoswine") == []
    read(b, 2, ["Mamoswine, come back!"])  # the row of Garchomp coming in is lost
    events.update(b)
    assert events.screen_shows("garchomp", mega=True) == [
        {"k": "enter", "side": "own", "mon": "garchomp"},
        {"k": "mega", "side": "own", "mon": "garchomp"},
    ]
    assert events.screen_shows("garchomp", mega=True) == [] and events.from_screen == 2
    events.to_turn(3, b)
    read(b, 2, ["Go! Garchomp!"])  # the lost row turns up later: not sent a second time
    assert events.update(b) == []
    assert not [p for e in events.events for p in problems(e)]


def test_their_pokemon_keep_the_form_the_preview_showed() -> None:
    preview = tuple({"top": [[n, 0.9]]} for n in ("Rotom Wash", "Alolan Ninetales", "Garchomp", "Charizard"))
    b = replace(battle(), opponent_preview=preview)
    events = BattleEvents("b-1", TEAM, preview)
    assert events.all()[0]["opp_preview"] == ["rotomwash", "ninetalesalola", "garchomp", "charizard"]
    read(b, 1, ["Go! Mamoswine!", "U- sent out Rotom!", "Move: The opposing Rotom used Hydro Pump!"])
    read(b, 2, ["HP Lost: Ninetales’s HP: 100% → 82%"], warnings=["start of log is not captured"])
    new = [e for e in events.update(b) if e.get("side") == "opp"]
    assert [(e["k"], e["mon"]) for e in new] == [
        ("enter", "rotomwash"), ("move", "rotomwash"), ("enter", "ninetalesalola"), ("hp", "ninetalesalola"),
    ]  # fmt: skip
    assert events.preview_fixes == [] and not [p for e in events.events for p in problems(e)]


def test_a_move_only_one_form_learns_names_the_form() -> None:
    preview = tuple({"top": [[n, 0.9]]} for n in ("Rotom", "Lucario", "Garchomp"))
    b, events = replace(battle(), opponent_preview=preview), BattleEvents("b-1", TEAM, preview)
    read(b, 1, ["Go! Mamoswine!", "U- sent out Rotom!", "Move: The opposing Rotom used Thunderbolt!"])
    events.update(b)
    assert events.all()[0]["opp_preview"] == ["rotom", "lucario", "garchomp"] and events.opp.active == "rotom"
    read(b, 2, ["Move: The opposing Rotom used Hydro Pump!", "HP Lost: Rotom’s HP: 100% → 90%"])
    events.update(b)
    assert events.all()[0]["opp_preview"] == ["rotomwash", "lucario", "garchomp"] and events.opp.active == "rotomwash"
    theirs = [e["mon"] for e in events.events if e.get("side") == "opp"]
    assert theirs == ["rotomwash"] * 4  # the earlier rows too, and the row after the move
    assert events.preview_fixes == [{"slot": 0, "was": "rotom", "now": "rotomwash", "by": "hydropump"}]
    assert not [p for e in events.events for p in problems(e)]


def test_no_enter_for_a_fainted_or_unlisted_opposing_pokemon() -> None:
    from pcsa.events.inferred import OppActive

    opp = OppActive(("glimmora", "lucario", "garchomp"), active="glimmora")
    hit = {"k": "hp", "side": "opp", "mon": "pikachu", "before_pct": 100, "after_pct": 50}
    assert opp.step(hit) == [hit] and opp.active == "glimmora"  # not in their preview: a misread name
    opp.step({"k": "faint", "side": "opp", "mon": "glimmora"})
    late = {"k": "status", "side": "opp", "mon": "glimmora", "status": "psn"}
    assert opp.active is None and opp.step(late) == [late]
    move = {"k": "move", "side": "opp", "mon": "lucario", "move": "closecombat"}
    assert [e["k"] for e in opp.step(move)] == ["enter", "move"] and opp.active == "lucario"
    assert opp.step({"k": "hp", "side": "own", "mon": "garchomp", "before": 9, "after": 1})[0]["k"] == "hp"


def test_a_pokemon_outside_the_preview_takes_the_weakest_unseen_slot() -> None:
    from pcsa.events.inferred import misread_slot

    preview = tuple({"top": [[n, s], *more]} for n, s, more in (
        ("Glimmora", 0.9, []), ("Lucario", 0.4, []), ("Garchomp", 0.7, [["Skeledirge", 0.2]])))
    ids = ["glimmora", "lucario", "garchomp"]
    assert misread_slot(preview, ids, set(), "skeledirge") == 2  # the slot whose other matches name it
    assert misread_slot(preview, ids, set(), "pikachu") == 1  # else the weakest match
    assert misread_slot(preview, ids, {"lucario"}, "pikachu") == 2 and misread_slot(preview, ids, set(ids), "x") is None
    b, events = battle(), BattleEvents("b-1", TEAM, PREVIEW)
    read(b, 1, ["Go! Mamoswine!", "U- sent out Glimmora!"])
    events.update(b)
    read(b, 2, ["U- withdrew Glimmora!", "U- sent out Skeledirge!"])
    events.update(b)
    assert events.all()[0]["opp_preview"] == ["glimmora", "skeledirge", "garchomp"]
    assert events.preview_fixes == [{"slot": 1, "was": "lucario", "now": "skeledirge"}]
    assert events.opp.active == "skeledirge"


def test_mid_turn_messages_become_a_screen_messages_message_and_never_events() -> None:
    """A replacement decided before turn 2's page is read: every message of the turn so far, converted as its log row
    would be, in a `screen_messages` of turn 2; the event list does not change and the log's rows all go out later."""
    b, events = battle(), BattleEvents("b-1", TEAM, PREVIEW)
    read(b, 1, ["Go! Mamoswine!", "U- sent out Glimmora!"])
    events.update(b)
    events.to_turn(2, b)  # the action request of turn 2 went out
    before = list(events.events)
    messages = ["The opposing Glimmora used Power Gem!", "It's super effective!", "A critical hit!",
                "You defeated nobody!", "Mamoswine fainted!"]  # fmt: skip
    screen = events.screen_messages(2, messages)
    assert screen is not None and screen == {"v": VERSION, "battle": "b-1", "type": "screen_messages", "turn": 2, "events": [
        {"k": "move", "side": "opp", "mon": "glimmora", "move": "powergem"}, {"k": "result", "how": "super"},
        {"k": "crit"}, {"k": "faint", "side": "own", "mon": "mamoswine"}]}  # fmt: skip
    assert events.screen_left_out == [{"k": "unread", "text": "You defeated nobody!"}]
    assert message_problems(screen) == [] and events.events == before and events.converter.unreadable == []
    later = events.screen_messages(2, [*messages, "U- sent out Lucario!"])  # all of the turn's messages again
    assert later is not None and later["events"][:4] == screen["events"]
    assert later["events"][4] == {"k": "enter", "side": "opp", "mon": "lucario"}
    assert events.screen_messages(3, messages) is None  # not the turn CG's Battle is at
    assert events.screen_messages(2, ["You defeated nobody!"]) is None  # nothing converts
    read(b, 2, ["Move: The opposing Glimmora used Power Gem!", "HP Lost: Mamoswine’s HP: 107 → 0",
                "Fainted: Mamoswine fainted!", "U- sent out Lucario!"])  # fmt: skip
    new = events.update(b)
    assert [e["k"] for e in new] == ["move", "hp", "faint", "enter"]  # every row once, in the log's order
    assert not [p for e in events.events for p in problems(e)]


def test_screen_messages_leave_out_what_the_turns_events_already_hold() -> None:
    """Turn 2's rows were read up to the faint before the replacement: those messages are not sent a second time (CG's
    Battle already has them), each matched once; the ones after them still go."""
    b, events = battle(), BattleEvents("b-1", TEAM, PREVIEW)
    read(b, 1, ["Go! Mamoswine!", "U- sent out Glimmora!"])
    events.update(b)
    events.to_turn(2, b)
    read(b, 2, ["Move: The opposing Glimmora used Power Gem!", "It’s super effective!",
                "HP Lost: Mamoswine’s HP: 107 → 0", "Fainted: Mamoswine fainted!"])  # fmt: skip
    events.update(b)
    before = list(events.events)
    messages = ["The opposing Glimmora used Power Gem!", "It's super effective!", "Mamoswine fainted!"]
    assert events.screen_messages(2, messages) is None
    later = [*messages, "It's super effective!", "U- sent out Lucario!"]  # a second result is not the first one again
    screen = events.screen_messages(2, later)
    assert screen is not None and screen["events"] == [
        {"k": "result", "how": "super"}, {"k": "enter", "side": "opp", "mon": "lucario"}]  # fmt: skip
    assert events.screen_left_out == [] and events.events == before


def test_the_screen_messages_ride_in_request_live_and_go_to_the_record_beside_the_request() -> None:
    b, events = battle(), BattleEvents("b-1", TEAM, PREVIEW)
    read(b, 1, ["Go! Mamoswine!"])
    events.update(b)
    screen = events.screen_messages(1, ["Mamoswine fainted!"])
    req = request(events, 1)
    live = decision_request(req, "forced")
    req = replace(req, live=with_screen(live, screen))
    builtin = Decision(1, Order.switch("Garchomp"), "/choose switch Garchomp", "player", "")
    record = live_messages("forced", req, builtin, events.converter)
    assert record["decision_request"] == live and record["screen_messages"] == screen
    assert history_entry({"live": record}, req, builtin)["screen_messages"] == screen  # type: ignore[index]
    assert with_screen(live, None) == live


def test_a_nickname_the_ocr_cannot_read_is_named_by_the_screen() -> None:
    """moto g play, 2 Dec 2026: an opposing Hippowdon nicknamed "シャイナー", read as "-" or "—" by the OCR."""
    from pcsa.live.battle_events import named_by_screen

    sprite = {"status": "matched", "name": "Hippowdon", "base_name": "Hippowdon", "score": 0.985}
    hp = {"text": "HP Lost: -'s HP: 100% → 63%", "reason": "not a legal name: MON='-'", "sprite": sprite}
    assert named_by_screen(hp, None) == "HP Lost: Hippowdon's HP: 100% → 63%"
    move = {"text": "Move: The opposing -used Ice Fang!", "reason": "not a legal name: MON='The opposing -'",
            "sprite": sprite}  # fmt: skip
    assert named_by_screen(move, None) == "Move: The opposing Hippowdon used Ice Fang!"
    no_sprite = {"text": "The opposing—'s Earthquake was disabled!", "reason": "not a legal name: MON='The opposing—'"}
    assert named_by_screen(no_sprite, "hippowdon") == "The opposing Hippowdon's Earthquake was disabled!"
    assert named_by_screen(no_sprite, None) is None  # nothing on the screen says who it is
    ability = {"text": "Ability: ' Sand Stream", "reason": "no known wording", "sprite": sprite}
    assert named_by_screen(ability, None) == "Ability: Hippowdon's Sand Stream"
    weak = {**hp, "sprite": {**sprite, "score": 0.6}}
    assert named_by_screen(weak, None) is None


def test_a_lead_the_screen_gave_is_not_sent_again_by_the_same_turns_row() -> None:
    """Run 20261203-031741-tower: the first log read failed, the screen gave our lead; the next read of turn 1 held
    "Go! Charizard!", which went out a second time ("own charizard enters while on the field")."""
    b, events = battle(), BattleEvents("b-1", TEAM, PREVIEW)
    events.to_turn(1, b)
    assert events.screen_shows("mamoswine") == [{"k": "enter", "side": "own", "mon": "mamoswine"}]
    read(b, 1, ["Go! Mamoswine!", "U- sent out Glimmora!"])
    new = events.update(b)
    assert [(e["k"], e.get("side")) for e in new] == [("enter", "opp")]
    assert [e for e in events.events if e.get("k") == "enter" and e.get("side") == "own"] == [
        {"k": "enter", "side": "own", "mon": "mamoswine"}
    ]

"""A forced replacement (after a faint, or a pivot: U-turn, Emergency Exit): who is leaving, the Offer, the Player's
answer, the taps, and what the game said to them.

The turn's battle messages (live/midturn.py) are read before anything is concluded from the bookkeeping: a "Go! X!"
that is not one of our replacement answers is a switch pcsa did not book, and X, not the booked active, is the one
on the field. After the taps, "<name> is already battling!" is the game refusing them: nothing is booked or reported
as played, that member is taken as the one on the field, and the next reading of the screen decides again.
"""

from __future__ import annotations

from dataclasses import replace

from pcsa.common import log
from pcsa.common.clock import Deadline
from pcsa.common.types import Observation, Screen
from pcsa.decide.api import Order, Request
from pcsa.decide.order_text import legal_text
from pcsa.decide.runner import Decision
from pcsa.live import decision_record, move_peek, request
from pcsa.live.battle_events import BattleEvents
from pcsa.live.team_check import check_team
from pcsa.live.turn_sync import (
    already_battling,
    book_entry_read,
    faints_from_log,
    leaving_slot,
    resync_party,
    undo_unregistered_swap,
)
from pcsa.run.battle_state import BattleRecord, same_name

SENT_IN = "forced replacement: sent in "  # our replacement answers in the battle's actions
LEAVING_PIVOT = "is leaving (pivot)"  # decide/offer_check.py: the Player named the member pcsa holds to be leaving


def answers(b: BattleRecord, turn: int) -> tuple[str, ...]:
    """The members our replacement answers sent in this turn, as `forced` records them."""
    return tuple(a.removeprefix(SENT_IN) for a in b.actions.get(turn, []) if a.startswith(SENT_IN))


def begin(pipeline, b: BattleRecord, obs: Observation, previous_forced: bool, messages: list[str]) -> tuple:
    """Party rows, the slot leaving on a pivot (else None), and the replacement deadline."""
    party = tuple(obs.fields.get("party", ()))
    check_team(b, party=[m.name for m in party])
    repeated = previous_forced and b.forced_choice is not None and b.forced_choice.get("turn") == b.current_turn()
    undo_unregistered_swap(b, repeated)
    entered = book_entry_read(b, messages, answers(b, b.current_turn()))  # before `leaving`: it names the active
    leaving = leaving_slot(b, party)
    resync_party(b, party)
    b.forced_attempts = b.forced_attempts + 1 if repeated else 1
    faints_from_log(b)
    if b.forced_attempts == 1:
        b.forced_choice = {"action": None, "first_seen": pipeline.clock.now(), "turn": b.current_turn()}
    assert b.forced_choice is not None
    # A screen that came back is the same replacement (the rows may list the fainted member last: 20261207-102628),
    # unless the messages have since shown another member on the field.
    if entered:
        b.forced_choice["leaving"] = leaving
    leaving = b.forced_choice.setdefault("leaving", leaving)
    until = b.forced_choice["first_seen"] + pipeline.cfg.timing.forced_retry_s
    return party, leaving, Deadline(pipeline.clock, until)


def forced(pipeline, b: BattleRecord, obs: Observation, previous_forced: bool) -> None:
    """One reading of the replacement screen: ask the Player, tap its member, book it unless the game refused."""
    messages = [m.text for m in pipeline.midturn.caught_up(pipeline.submitted_at)]
    if messages:
        log.event("mid_turn_messages", battle=b.index, turn=b.current_turn(), messages=messages)
    party, leaving, deadline = begin(pipeline, b, obs, previous_forced, messages)
    assert b.forced_choice is not None
    events = pipeline.events_for(b)
    new = events.update(b)
    screen = screen_messages(b, events, messages) if pipeline.cfg.cg.mid_turn_events else None
    # A repeated replacement screen is a retry: the game cannot refuse a healthy member.
    active = leaving if leaving is not None else b.visible_order[0]
    member = move_peek.member_of(b, pipeline.team, active)
    offer = request.forced_offer(b, party, leaving)
    hints = pipeline._hints(b, events, member, active, ())
    req = request.build(b, pipeline.team, events, offer, hints, deadline.at)
    live = decision_record.decision_request(req, "forced", retry=b.forced_attempts > 1)
    req = replace(req, live=decision_record.with_screen(live, screen))
    if b.forced_attempts > 1:
        decision_record.unconfirmed(b, b.forced_choice.get("seq"), "the replacement screen came back")
    decision = pipeline.runner.decide(req)
    conflict = pivot_conflict(b, req, decision, messages)
    order = decision.order
    if order.kind != "switch":
        order = next((Order.switch(s.name) for s in offer.switches), order)
    slot = b.slot_of(order.name) if order.kind == "switch" else None
    named = [m.row for m in party if order.name and same_name(m.name, order.name) and not m.fainted]
    if order.kind != "switch" or (len(named) != 1 and slot is None):
        # A replacement screen with nobody to send in (the last member goes in by itself): tap nothing.
        log.warning("forced_without_switch", battle=b.index, turn=b.current_turn(), reason=decision.reason)
        pipeline.clock.sleep(pipeline.cfg.timing.post_action_wait_s)
        return
    b.forced_choice.update(action=order.name, seq=req.request_id)
    pipeline._save(b, "forced", req, decision, b.current_turn(), new, pivot=leaving is not None,
                   attempt=b.forced_attempts, **({"conflict": conflict} if conflict else {}))  # fmt: skip
    row = named[0] if len(named) == 1 else b.visible_order.index(slot)  # type: ignore[arg-type]
    _send_in(pipeline, b, obs, req, decision, (order, row))


def _send_in(
    pipeline, b: BattleRecord, obs: Observation, req: Request, decision: Decision, target: tuple[Order, int]
) -> None:
    """The taps on `target` (the order and its row on the screen), then its booking; a member the game refused is
    not booked (`_refused`)."""
    (order, row), clock, timing, executor = target, pipeline.clock, pipeline.cfg.timing, pipeline.phone.executor
    assert b.forced_choice is not None
    began = clock.now()
    plan = executor.plan_forced(row, obs.fields.get("focused_row"))
    result = executor.execute(plan, Screen.FORCED, pipeline.phone.device, clock, timing.inter_tap_s)
    b.forced_at = clock.now()
    if result.error:
        decision_record.unconfirmed(b, req.request_id, result.error)
    clock.sleep(timing.refusal_read_s)
    refusal = already_battling([m.text for m in pipeline.midturn.caught_up(began)])
    label, turn = decision_record.choice_label(b, order), b.current_turn()
    log.event("turn", battle=b.index, turn=turn, action=f"forced-{label}", degrade=decision.source,
              reason=decision.reason, pivot=b.forced_choice.get("leaving") is not None,
              **({"refused": refusal} if refusal else {}))  # fmt: skip
    if refusal:
        _refused(pipeline, b, req, order, refusal)
        return
    b.actions.setdefault(turn, []).append(f"{SENT_IN}{order.name}")
    visible = b.visible_order
    visible[0], visible[row] = visible[row], visible[0]
    b.forced_choice["swapped"] = row  # undone if the replacement screen comes back (begin)
    clock.sleep(max(0.0, timing.post_action_wait_s - timing.refusal_read_s))


def _refused(pipeline, b: BattleRecord, req: Request, order: Order, refusal: str) -> None:
    """The game answered our taps with "<name> is already battling!" (run 20261207-211628-run battle 1: Golisopod
    was tapped while on the field, booked as sent in and reported to CG as played). That member is the one on the
    field and the one leaving; nothing is booked as sent in, CG gets no `played`, and the wait is short so that the
    screen, still up, is read and decided again within the replacement's deadline."""
    assert b.forced_choice is not None
    slot, turn = b.slot_of(order.name), b.current_turn()
    log.warning("replacement_refused", battle=b.index, turn=turn, member=order.name, message=refusal)
    decision_record.unconfirmed(b, req.request_id, f"the game refused {order.name}: already battling")
    b.actions.setdefault(turn, []).append(f"forced replacement refused: {order.name} is already battling")
    if slot is not None:
        b.record_switch(slot)
        b.forced_choice["leaving"] = slot
    pipeline.clock.sleep(pipeline.cfg.timing.party_settle_s)


def pivot_conflict(b: BattleRecord, req: Request, decision: Decision, messages: list[str]) -> dict | None:
    """The Player overruled for naming the member pcsa holds to be leaving by a pivot: both sides, logged at ERROR
    and kept in the decision record. One of the two is wrong about who is on the field, and on 8 Dec 2026 it was
    pcsa (run 20261207-211628-run battle 1 decision 12: CG's Dragonite was right, Golisopod was on the field)."""
    if decision.source in decision_record.NOT_FALLBACK or LEAVING_PIVOT not in (decision.reason or ""):
        return None
    said = (decision.notes.get("overruled") or {}).get("cg")  # CG's reply notes (decide/runner.py keeps them)
    cg = said if isinstance(said, dict) else {}
    conflict = {
        "player_answer": [r.get("order") for r in decision.rejected],
        "player_legal": cg.get("legal"),
        "offer": legal_text(req.offer),
        "leaving": req.offer.leaving,
        "tapped": decision.text,
        "booked_order": [b.names[slot] for slot in b.visible_order] if b.names else [],
        "screen_messages": list(messages),
    }
    log.error("pivot_overrule", battle=b.index, turn=b.current_turn(), request=req.request_id, **conflict)
    return conflict


def screen_messages(b: BattleRecord, events: BattleEvents, messages: list[str]) -> dict | None:
    """The turn's battle messages so far as LIVE's `screen_messages`, sent before the replace request; none of
    them enters the event list (the log's rows come later, in their own order)."""
    turn = b.current_turn()
    screen = events.screen_messages(turn, messages, answers(b, turn))
    if events.screen_left_out:
        log.event("screen_messages_left_out", battle=b.index, turn=turn, events=events.screen_left_out)
    if screen is not None:
        log.event("screen_messages", battle=b.index, turn=turn, events=screen["events"])
    elif messages and turn != events.turn:
        log.warning("screen_messages_not_sent", battle=b.index, turn=turn, events_turn=events.turn)
    return screen

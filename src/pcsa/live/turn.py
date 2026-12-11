"""One battle turn: peek the moves when needed, read the log within its budget, grow the battle's events, build
the Request, ask the runner, tap. With `timing.move_peek: when_needed` the peek is left out unless move_peek.py
names a reason for it. The Request carries the log rows and the LIVE events."""

from __future__ import annotations

from dataclasses import replace
from typing import Protocol

from pcsa.battle import hints
from pcsa.battle.teams import OwnMember, Team
from pcsa.common import log
from pcsa.common.clock import Clock, Deadline
from pcsa.common.config import AgentConfig
from pcsa.common.types import Observation, Screen, SemanticAction
from pcsa.decide.api import Hints, Order, Request
from pcsa.decide.order_text import move_id
from pcsa.decide.runner import Decision, Runner
from pcsa.live import decision_record, forced_turn, move_list, move_peek, party_switch, request
from pcsa.live.action_check import verify_last_action
from pcsa.live.battle_events import BattleEvents
from pcsa.live.log_absent import LogAbsent
from pcsa.live.log_reader import LogReader, LogVisit
from pcsa.live.midturn import MidTurnReader
from pcsa.live.taps import ExecResult
from pcsa.live.team_check import check_team
from pcsa.live.turn_sync import check_identity, faints_from_log
from pcsa.run.battle_state import BattleRecord, action_detail, same_name
from pcsa.run.recorder import Recorder

MIN_NEW_TURN_MOVE_TIME = 15  # a lower reading on a fresh action screen is an OCR drop of the first digit


class LogSaving(Protocol):
    """live/log_save.LogSaver: writes the battle's log files after a visit that changed them."""

    def after_visit(self, b: BattleRecord, team: Team | None) -> bool: ...


class TurnPipeline:
    def __init__(
        self,
        phone,
        runner: Runner,
        recorder: Recorder,
        config: AgentConfig,
        clock: Clock,
        *,
        seed: int = 0,
        saver: LogSaving | None = None,
    ) -> None:
        self.phone = phone
        self.runner = runner
        self.rec = recorder
        self.cfg = config
        self.clock = clock
        self.seed = seed
        self.team: Team | None = None  # set by the session once the team sheet is read
        self.logs = LogReader(phone, recorder, config, clock)
        self.log_absent = LogAbsent(phone)  # a visit without its rows whose action screen left
        self.saver = saver
        self._events: dict[str, BattleEvents] = {}
        line = lambda crop: phone.reader.line(crop)  # noqa: E731 (the reader is looked up when a message is read)
        self.midturn = MidTurnReader(self._streamed, phone.profile.viewport, line, clock)
        self.submitted_at = clock.now()  # our last action's taps: the turn's battle messages are read after it
        self.on_action = True  # the action screen was seen last this turn (live/move_list.py, the log's close)
        self.turn_at = clock.now()  # the capture of this turn's action screen: a battle message after it is its play
        self.log_at = self.turn_at  # the end of the last log visit: the reader also reads rows off our open panel

    def _streamed(self, after: float) -> list:
        stream = getattr(self.phone.device, "stream", None)
        return stream.since(after) if stream is not None else []

    # Battle events ------------------------------------------------------------------------------------
    def events_for(self, b: BattleRecord) -> BattleEvents:
        """This battle's event list; rebuilt from the log (all rows again) when new or when the team arrived."""
        events = self._events.get(b.battle_id)
        if events is None or (events.team is None and self.team is not None):
            events = BattleEvents(b.battle_id, self.team, tuple(b.opponent_preview))
            self._events = {b.battle_id: events}
            events.update(b)
        return events

    def end(self, b: BattleRecord, result: str) -> tuple[dict, ...]:
        """Rows not yet in the list, then `end`; returns the whole list for the Player's battle_end."""
        events = self.events_for(b)
        events.update(b)
        events.end(result)
        self.rec.write_json(f"{b.dir}/events.json", {"battle": b.battle_id, "events": list(events.all())})
        return events.all()

    def _save_log(self, b: BattleRecord) -> None:
        if self.saver is None:
            try:
                from pcsa.live.log_save import LogSaver  # imported on first use

                self.saver = LogSaver(self.rec, self.seed)  # type: ignore[assignment]
            except (ImportError, TypeError) as error:
                log.warning("log_saver_missing", reason=str(error))
                self.saver = _NoSaver()
        assert self.saver is not None
        self.saver.after_visit(b, self.team)

    # Screens ----------------------------------------------------------------------------------------
    def peek(self, b: BattleRecord, deadline: Deadline | None = None) -> Observation | None:
        """Fight -> capture -> Back (live/move_list.py). None when the move list never showed, or the battle ended."""
        return move_list.peek(self, b, deadline)

    # Action turn ---------------------------------------------------------------------------------------
    def _begin_action(
        self, b: BattleRecord, obs: Observation, t0: float, repeated: bool
    ) -> tuple[int, Deadline, str | None, bool]:
        """Bookkeeping for one action screen: the visit number, the turn's end, the active name on the screen, and
        `repeated` (void after a dropped visit: no taps since)."""
        b.forced_attempts, b.forced_choice = 0, None
        b.action_visits += 1
        self.turn_at = t0
        move_time = obs.fields.get("move_time")
        active_name = obs.fields.get("active_name")
        if b.action_visits == 1:
            b.observed["lead"] = active_name
        opponent = obs.fields.get("opponent_name")
        if opponent and not any(same_name(opponent, seen) for seen in b.opponents):
            b.opponents.append(opponent)
        timed = isinstance(move_time, int) and move_time >= MIN_NEW_TURN_MOVE_TIME
        budget = min(float(move_time) if timed else self.cfg.timing.max_turn_s, self.cfg.timing.max_turn_s)  # type: ignore[arg-type]
        return b.action_visits, Deadline(self.clock, t0 + budget), active_name, self.log_absent.repeated(repeated)

    def _hints(
        self, b: BattleRecord, events: BattleEvents, member: OwnMember | None, active: int, refused: tuple[int, ...]
    ) -> Hints:
        return hints.build(
            events.all(),
            events.mon(member),
            member,
            refused=refused,
            offsets=move_peek.offsets(b, active),
            mega_spent=b.mega_spent or b.mega_used,
        )

    def action(self, b: BattleRecord, obs: Observation, t0: float, repeated: bool = False) -> None:  # noqa: PLR0915
        """`repeated`: the poll before this one also showed the action screen (the taps may not have gone through)."""
        visit, end, active_name, repeated = self._begin_action(b, obs, t0, repeated)
        why = move_peek.why_before_log(self.cfg.timing.move_peek, b, self.team, repeated)
        looks = end.minus(self.cfg.degrade.tap_reserve_s + self.cfg.degrade.decide_reserve_s)  # the taps' time held
        self.on_action = True
        peek = self.peek(b, looks) if why else None
        if b.outcome == "opponent_forfeit":
            return  # the battle is over: no log, no decision, no taps
        turn_before = b.last_turn
        log_info = self.logs.collect_log(b, visit, looks.minus(0.0 if why else self.cfg.timing.move_look_s))
        self.log_at = self.clock.now()
        self.on_action = move_list.after_log(self.on_action, log_info)
        self._save_log(b)
        if self.log_absent.drop(b, visit, log_info):
            return  # run 20261204-172904-run: the screen left with no row read; the next action screen reads them
        last = b.last_action or {}
        same_turn = move_peek.same_turn(b, last, log_info)
        verify_last_action(b)
        check_team(b, active=active_name)
        resynced = check_identity(b, active_name)
        faints_from_log(b)
        turn = b.current_turn()
        events = self.events_for(b)
        new = events.update(b)
        events.to_turn(turn, b)
        active = b.visible_order[0]
        member = move_peek.member_of(b, self.team, active)
        refused = move_peek.refused_moves(last, turn, same_turn, repeated)
        _unconfirmed_retry(b, last, same_turn and not refused)
        t = move_peek.Turn(
            member, events.mon(member), active, same_turn, resynced, log_info, turn_before,
            events.all(), tuple(new), self._hints(b, events, member, active, ()),
        )  # fmt: skip
        if why is None and (why := move_peek.why_after_log(b, t)) is not None:
            peek = self.peek(b, looks)
            if b.outcome == "opponent_forfeit":
                return
        was_pending = b.mega_pending
        move_peek.settle_mega(b, t, peek, why)
        same_mon = bool(b.names) and last.get("active_name") == b.names[active]
        megaed = was_pending and b.mega_used and same_mon
        new = [*new, *self._from_screen(b, events, t, active_name, megaed)]
        refused_order = _refused_order(events, last, refused)
        notes: list[str] = []
        offer = request.action_offer(b, member, peek, refused, notes)
        req = request.build(b, self.team, events, offer, self._hints(b, events, member, active, refused), end.at)
        live = decision_record.decision_request(req, "action", refused=refused_order, retry=same_turn)
        req = replace(req, live=live)
        decision = self.runner.decide(req)
        path = {"same_turn": same_turn, "peek": why or move_peek.SKIPPED, "refused": list(refused)}
        self._save(b, "action", req, decision, turn, new, visit=visit, log_turn=log_info.turn, screen=notes, **path)
        result, taken = self._submit(b, decision.order, peek, end.minus(self.cfg.degrade.tap_reserve_s))
        if result.error or not taken or not self.on_action:
            why_not = "the party screen stayed up" if not taken else "the action screen was not shown"
            path["why_not"] = result.error or why_not
            decision_record.unconfirmed(b, req.request_id, path["why_not"])
        elapsed = (result.last_tap_at or self.clock.now()) - t0
        self._after_action(b, req, decision, turn, log_info, path, elapsed, t0, taken)
        self.clock.sleep(self.cfg.timing.post_action_wait_s)

    def _from_screen(self, b: BattleRecord, events: BattleEvents, t, shown: str | None, megaed: bool) -> list[dict]:
        """Events for what the screen shows and the log read lost, when the screen names our active."""
        name = b.names[t.active] if b.names else None
        if shown is None or name is None or not same_name(shown, name):
            return []
        added = events.screen_shows(t.mon, megaed)
        if added:
            log.event("events_from_screen", battle=b.index, turn=b.current_turn(), events=added)
        return added

    def _submit(
        self, b: BattleRecord, order: Order, peek: Observation | None, backs: Deadline
    ) -> tuple[ExecResult, bool]:
        """Our action's taps, once the action screen is confirmed or the last seconds before `backs` are reached
        (live/move_list.py settle_action), and none when the turn is already resolving; the turn's battle messages
        are read from here on (live/midturn.py)."""
        if move_list.settle_action(self, b, backs):
            out = self._tap_action(b, order, peek)
        else:
            out = ExecResult(error=move_list.ALREADY_RESOLVING + "the decision's taps"), False
        playing = (out[0].error or "").startswith(move_list.ALREADY_RESOLVING)  # its messages began before now
        self.submitted_at = move_list.play_from(self) if playing else self.clock.now()
        if getattr(self.phone.device, "stream", None) is not None:
            self.midturn.start()
        return out

    def _tap_action(self, b: BattleRecord, order: Order, peek: Observation | None) -> tuple[ExecResult, bool]:
        if order.kind == "switch":
            slot = b.slot_of(order.name)
            if slot is not None:
                return party_switch.switch(self, b, slot)  # the row by name from the party screen
            log.warning("switch_target_unknown", battle=b.index, name=order.name, names=list(b.names))
            return ExecResult(error=f"no slot for {order.name}"), False
        executor = self.phone.executor
        fields = peek.fields if peek else {}
        plan = executor.plan_move(order.row, order.mega, fields.get("focused_row"), fields.get("mega_target"))
        return executor.execute(plan, Screen.ACTION, self.phone.device, self.clock, self.cfg.timing.inter_tap_s), True

    def _after_action(
        self,
        b: BattleRecord,
        req: Request,
        decision: Decision,
        turn: int,
        log_info: LogVisit,
        path: dict,
        elapsed: float,
        t0: float,
        taken: bool = True,
    ) -> None:
        order, same_turn = decision.order, path["same_turn"]
        label = decision_record.choice_label(b, order)
        active_name = b.names[b.visible_order[0]] if b.names else None
        record = {"visit": b.action_visits, "turn": turn, "action": label, "degrade": decision.source}
        record.update(
            log_s=log_info.seconds,
            first_capture_to_last_tap_s=round(elapsed, 2),
            same_turn_retry=same_turn,
            peek=path["peek"],
        )
        b.turns.append(record)
        log.event("turn", battle=b.index, reason=decision.reason, elapsed_s=round(elapsed, 1),
                  log_turn=log_info.turn, **record)  # fmt: skip
        if elapsed > self.cfg.timing.max_turn_s:
            log.warning("turn_overrun", battle=b.index, turn=turn, elapsed_s=round(elapsed, 1))
        slot = b.slot_of(order.name) if order.kind == "switch" else None
        move = move_id(order, req.offer) if order.kind == "move" else None
        action = SemanticAction("move", move=order.row, mega=order.mega) if order.kind == "move" else None
        action = action or SemanticAction("switch", slot=slot)
        retry = " [retry]" if same_turn else ""
        missed = "" if taken else f" [not taken: {path.get('why_not') or 'the party screen stayed up'}]"
        b.actions.setdefault(turn, []).append(action_detail(action, move, order.name) + retry + missed)
        if order.kind == "switch" and slot is not None and taken:
            b.record_switch(slot)
        if order.kind == "move" and order.mega:
            b.mega_pending = True
        b.last_action = {
            "label": label,
            "kind": order.kind,
            "turn": turn,
            "move_name": move,
            "move_id": move,
            "mega": order.mega,
            "switch_name": order.name,
            "active_name": active_name,
            "log_turn": log_info.turn,
            "log_rows": move_peek.log_rows(b, log_info.turn),
            "refused": tuple(path["refused"]),
            "at": t0,
            "until": req.deadline,  # the turn's end: a move list after it is not this decision's
            "seq": req.request_id,
            "delivered": self.on_action,  # False: the taps went to a surface left open, not the action screen
        }

    # Forced replacement --------------------------------------------------------------------------------
    def forced(self, b: BattleRecord, obs: Observation, previous_forced: bool) -> None:
        """A replacement screen (live/forced_turn.py)."""
        forced_turn.forced(self, b, obs, previous_forced)

    def _screen_messages(self, b: BattleRecord, events: BattleEvents, messages: list[str]) -> dict | None:
        return forced_turn.screen_messages(b, events, messages)

    # Helpers ---------------------------------------------------------------------------------------------
    def _save(self, b: BattleRecord, kind: str, req: Request, decision: Decision, turn: int, new, **extra) -> None:
        events = self.events_for(b)
        decision_record.save(
            self.rec, b, kind, req, decision, turn=turn, player=getattr(self.runner.player, "name", "?"),
            converter=events.converter, gaps=[e for e in new if e.get("k") == "gap"], **extra,
        )  # fmt: skip


def _unconfirmed_retry(b: BattleRecord, last: dict, unconfirmed: bool) -> None:
    """The last decision's taps did not show in the log and the game refused nothing: CG gets no `played` for it."""
    if unconfirmed:
        why = "the action screen came back without a new row"
        decision_record.unconfirmed(b, last.get("seq"), why if last.get("delivered", True) else "taps not delivered")


def _refused_order(events: BattleEvents, last: dict, refused: tuple[int, ...]) -> dict | None:
    """The last order as refused by the game; never one whose taps did not reach the action screen."""
    if not refused or not last.get("move_id") or last.get("delivered") is False:
        return None
    order = {"kind": "move", "move": last["move_id"], "mega": bool(last.get("mega"))}
    events.refused(order)
    return order


class _NoSaver:
    def after_visit(self, b: BattleRecord, team: Team | None) -> bool:
        return False

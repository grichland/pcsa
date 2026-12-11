"""The look at the move list (the peek): Fight, read the list, Back.

A look that meets another surface (the log panel a Back tap left open) backs out of it with checked Back taps,
confirms the action screen on a fresh observation, and looks once more when the turn has the time; never a third
time. `pipeline.on_action` says whether the action screen was seen last; when it was not, the decision's taps wait
for one more look and back-out (to_action), and taps that still went to a surface left open are told apart.

The action screen is not taken for granted after the look's own Back tap, nor after a log visit whose panel went
away by itself (run 20261207-211628-run battle 1, visits 11 and 14: one View Log tap, the log, the action screen,
then a party-layout "Battle Info" surface; three decision taps went out unseen). The decision's taps wait for the
action screen (settle_action): Back out of a surface that has one, else wait and read again with no tap, since
nothing is known to close that surface. They go blind only in the turn's last seconds, and not at all once the
turn is already resolving.
"""

from __future__ import annotations

from pcsa.common import log
from pcsa.common.clock import Deadline
from pcsa.common.types import Observation, Screen
from pcsa.live import move_peek
from pcsa.live.midturn import forfeit_since
from pcsa.run.battle_state import BattleRecord

STRAY = (Screen.MOVES, Screen.PARTY, Screen.LOG)
SETTLED = (Screen.MOVES, Screen.FORFEIT_MSG, Screen.LOG)  # read no further: none of these turns into the list
PANEL_GONE = "panel_not_open"  # live/log_collector.py: two captures of the visit did not show the log panel
RESOLVING = ("battle message", "Communicating")  # phone/screens.py rules: a choice is made, the turn plays
ALREADY_RESOLVING = "the turn was already resolving before "  # ... "the Pokemon tap", "the decision's taps"


def peek(pipeline, b: BattleRecord, deadline: Deadline | None = None) -> Observation | None:
    """The move list as read, or None when it never showed or the battle already ended."""
    to_action(pipeline, b, deadline)  # the log's close left the panel up: Back first, not Fight on the panel
    if not pipeline.on_action:
        log.warning("peek_skipped", battle=b.index)  # no Fight tap on a surface that is not the action screen
        return None
    timing = pipeline.cfg.timing
    for attempt in range(1, timing.move_looks + 1):
        if forfeit_since(pipeline.midturn, max(pipeline.submitted_at, b.clock_started)):
            b.outcome = b.outcome or "opponent_forfeit"
            log.event("forfeit_before_peek", battle=b.index)
            return None  # no Fight tap on an ended battle
        obs = _look(pipeline)
        if obs is not None and obs.screen == Screen.MOVES:
            pipeline.on_action = True
            return _back_from_moves(pipeline, obs)
        if obs is not None and obs.screen == Screen.FORFEIT_MSG:
            if b.outcome is None:
                b.outcome = "opponent_forfeit"  # the message shows only here; the next poll is the options screen
            log.event("forfeit_in_peek", battle=b.index)
            return None
        log.warning("peek_failed", battle=b.index, screen=str(obs.screen) if obs else None, attempt=attempt)
        if obs is None or obs.screen not in STRAY:
            return None
        back = pipeline.phone.navigator.back_out(obs, deadline, look=True)
        pipeline.on_action = back is not None and back.screen == Screen.ACTION
        no_time = deadline is not None and deadline.remaining() < timing.move_look_s
        if not pipeline.on_action or attempt == timing.move_looks or no_time:
            return None
        log.event("peek_retry", battle=b.index, after=str(obs.screen))
    return None


def after_log(on_action: bool, visit) -> bool:
    """Whether the action screen is known to show after the log visit: not when its panel was left open, and not
    when the visit ended on captures without the panel (it never opened, or went away by itself with another surface
    coming up); the decision's taps then look first."""
    if visit.stop_reason == PANEL_GONE:
        return False
    return on_action if visit.left_open is None else not visit.left_open


def play_from(pipeline) -> float:
    """The time from which a battle message read is this turn's play: the capture of its action screen, or the end
    of its log visit when later. The mid-turn reader also reads rows off our own open log panel (261 of 3213 visits
    of 5-7 Dec; run 20261207-102628-run 16:08:56: "Go! Golisopod!", a row of an earlier turn, read just before the
    visit's close); such a row is not the turn playing."""
    return max(pipeline.turn_at, pipeline.log_at)


def resolving(pipeline, obs: Observation | None = None) -> bool:
    """Our action turn is already being played: `obs` shows a battle message or the wait for the opponent, or a
    battle message was read since the turn's action screen and log visit (play_from). The choice was the game's
    timer's or another input's; our taps would land on the turn playing out, or on the next one."""
    if obs is not None and obs.screen == Screen.WAIT and any(rule in (obs.reason or "") for rule in RESOLVING):
        return True
    return bool(pipeline.midturn.since(play_from(pipeline)))


def to_action(pipeline, b: BattleRecord, deadline: Deadline | None) -> Observation | None:
    """Before the decision's taps, when the action screen was not seen last (the log left open after the visit or a
    failed peek): look, and back out of the surface still shown. A no-op when the action screen was seen last.
    Returns the last observation made (None: none was needed)."""
    if pipeline.on_action:
        return None
    obs, _ = pipeline.phone.observe("back")
    shown = obs.screen
    if shown in STRAY:
        obs = pipeline.phone.navigator.back_out(obs, deadline, look=True) or obs
    pipeline.on_action = obs.screen == Screen.ACTION
    log.event("back_to_action", battle=b.index, shown=str(shown), reached=pipeline.on_action)
    return obs


def settle_action(pipeline, b: BattleRecord, deadline: Deadline | None) -> bool:
    """The action screen confirmed before the decision's taps (to_action). While another surface shows, wait and
    read again: Back leaves the log, the move list and the party menu; nothing is tapped on any other surface.
    True when the taps may go: the action screen shows, or (unseen, as a last resort) the taps' deadline is within
    timing.blind_last_s. False when the turn is already resolving: no taps at all."""
    obs = to_action(pipeline, b, deadline)
    while not pipeline.on_action:
        shown = str(obs.screen) if obs is not None else None
        if resolving(pipeline, obs):
            log.warning("turn_already_resolving", battle=b.index, before="the decision's taps", screen=shown)
            return False
        if deadline is None or deadline.remaining() <= pipeline.cfg.timing.blind_last_s:
            log.warning("blind_taps", battle=b.index, shown=shown)
            return True
        pipeline.clock.sleep(pipeline.cfg.timing.reread_s)
        obs = to_action(pipeline, b, deadline)
    return True


def _look(pipeline) -> Observation | None:
    """Fight, then the screen once the list has had time to show."""
    phone, clock, cfg = pipeline.phone, pipeline.clock, pipeline.cfg
    executor = phone.executor
    executor.execute([executor.point("fight")], Screen.ACTION, phone.device, clock, 0.0)
    clock.sleep(cfg.timing.fight_settle_s)
    obs = None
    for _ in range(cfg.degrade.peek_attempts):
        obs, _ = phone.observe("peek")
        if obs.screen in SETTLED:
            break  # the forfeit message shows once (run 20261202-211741-tower: the next poll was a message)
        clock.sleep(0.4)
    return move_peek.settled_moves(phone, clock, obs)


def _back_from_moves(pipeline, obs: Observation) -> Observation:
    """Back from the move list. The tap is not taken for done: the decision's taps confirm the action screen first
    (to_action; in run 20261207-211628-run battle 1 turn 12 a move was committed right after this tap, unseen)."""
    phone = pipeline.phone
    if phone.navigator.close_move_info(obs).screen != Screen.MOVES:
        return obs
    executor = phone.executor
    executor.execute([executor.point("move_back")], Screen.MOVES, phone.device, pipeline.clock, 0.0)
    pipeline.clock.sleep(pipeline.cfg.timing.back_settle_s)
    pipeline.on_action = False
    return obs

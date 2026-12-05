"""The look at the move list (the peek): Fight, read the list, Back.

A look that meets another surface (the log panel a Back tap left open) backs out of it with checked Back taps,
confirms the action screen on a fresh observation, and looks once more when the turn has the time; never a third
time. `pipeline.on_action` says whether the action screen was seen last; when it was not, the decision's taps wait
for one more look and back-out (to_action), and taps that still went to a surface left open are told apart.
"""

from __future__ import annotations

from pcsa.common import log
from pcsa.common.clock import Deadline
from pcsa.common.types import Observation, Screen
from pcsa.live import move_peek
from pcsa.live.midturn import forfeit_since
from pcsa.run.battle_state import BattleRecord

LOOK_S = 6.0  # a look at the move screen: Fight, the list read, Back
LOOKS = 2  # the look, and one more after backing out of another surface
STRAY = (Screen.MOVES, Screen.PARTY, Screen.LOG)
SETTLED = (Screen.MOVES, Screen.FORFEIT_MSG, Screen.LOG)  # read no further: none of these turns into the list


def peek(pipeline, b: BattleRecord, deadline: Deadline | None = None) -> Observation | None:
    """The move list as read, or None when it never showed or the battle already ended."""
    to_action(pipeline, b, deadline)  # the log's close left the panel up: Back first, not Fight on the panel
    for attempt in range(1, LOOKS + 1):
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
        if not pipeline.on_action or attempt == LOOKS or (deadline is not None and deadline.remaining() < LOOK_S):
            return None
        log.event("peek_retry", battle=b.index, after=str(obs.screen))
    return None


def to_action(pipeline, b: BattleRecord, deadline: Deadline | None) -> None:
    """Before the decision's taps, when the action screen was not seen last (the log left open after the visit or a
    failed peek): look, and back out of the surface still shown. A no-op when the action screen was seen last."""
    if pipeline.on_action:
        return
    obs, _ = pipeline.phone.observe("back")
    shown = obs.screen
    if shown in STRAY:
        obs = pipeline.phone.navigator.back_out(obs, deadline, look=True)
    pipeline.on_action = obs is not None and obs.screen == Screen.ACTION
    log.event("back_to_action", battle=b.index, shown=str(shown), reached=pipeline.on_action)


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
    phone = pipeline.phone
    if phone.navigator.close_move_info(obs).screen != Screen.MOVES:
        return obs
    executor = phone.executor
    executor.execute([executor.point("move_back")], Screen.MOVES, phone.device, pipeline.clock, 0.0)
    pipeline.clock.sleep(pipeline.cfg.timing.back_settle_s)
    return obs

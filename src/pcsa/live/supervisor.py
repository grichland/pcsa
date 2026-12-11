"""Keep playing: build a session, run it, and on anything recoverable build another on the same run state."""

from __future__ import annotations

from collections.abc import Callable

from pcsa.common import log
from pcsa.common.clock import Clock
from pcsa.common.config import RunConfig
from pcsa.common.errors import Recoverable, SafetyStop
from pcsa.live.session import Session
from pcsa.run.battle_state import RunState

HOUR_S = 3600.0


def supervise(state: RunState, build: Callable[[RunState], Session], clock: Clock, run: RunConfig) -> str:
    """Returns how the run ended: completed | safety_stop | interrupted | too_many_restarts. `run`: the run
    section's restart cap and backoff."""
    restart_times: list[float] = []
    while not state.done():
        try:
            build(state).run()
            if state.done():
                break
            raise Recoverable("session finished early")
        except SafetyStop as error:
            log.warning("safety_stop", reason=str(error))
            return "safety_stop"
        except KeyboardInterrupt:
            log.event("interrupted")
            return "interrupted"
        except Recoverable as error:
            reason = str(error)
        except Exception as error:
            log.exception("session_crash", kind=type(error).__name__)
            reason = f"crash: {type(error).__name__}: {error}"
        now = clock.now()
        restart_times = [t for t in restart_times if now - t < HOUR_S] + [now]
        if len(restart_times) > run.max_restarts_per_hour:
            log.warning("too_many_restarts", count=len(restart_times))
            return "too_many_restarts"
        state.restarts += 1
        state.save()
        backoff = run.restart_backoff_s
        delay = backoff[min(len(restart_times) - 1, len(backoff) - 1)]
        log.event("session_restart", restart=state.restarts, reason=reason, delay_s=delay)
        clock.sleep(delay)
    if state.rating_reached():  # run.stop_rating: the lobby ended the run before another battle
        log.event("stop_rating_reached", rating=state.latest_rating(), stop_rating=state.stop_rating)
    return "completed"

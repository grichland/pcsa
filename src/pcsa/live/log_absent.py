"""An action visit whose View Log tap opened nothing and read no row.

Run 20261204-172904-run, battle 2, visit 6: the action screen went within 2 s of the tap (the turn played out with
Ice Punch, a move pcsa never tapped), both View Log taps found no panel, and pcsa still decided and tapped into the
running turn without the turn's rows. Now the screen is looked at once more: when it is no longer the action screen
the visit is dropped (no decision, no tap) and the next action screen reads the log, paging back to missed turns.
Still the action screen (or the second time in one turn), the decision goes without the rows, logged as such.
"""

from __future__ import annotations

from pcsa.common import log
from pcsa.common.types import Screen
from pcsa.live.log_reader import LogVisit
from pcsa.run.battle_state import BattleRecord

PANEL_NOT_OPEN = "panel_not_open"
# Screens where the turn is still ours to choose: the decision's taps follow (live/turn.py).
STILL_CHOOSING = (Screen.ACTION, Screen.MOVES, Screen.PARTY, Screen.SWITCH_POPUP, Screen.FORCED)


class LogAbsent:
    """Decides whether an action visit without its log rows is dropped; remembers a drop for the next visit."""

    def __init__(self, phone) -> None:
        self.phone = phone  # its observe(tag) is looked up when needed
        self.dropped_at: tuple[str, int | None] | None = None  # (battle, last turn read) of the last drop
        self.just_dropped = False  # the last visit was dropped: no taps since

    def repeated(self, repeated: bool) -> bool:
        """The session's `repeated` (the poll before was the action screen) is void after a dropped visit."""
        dropped, self.just_dropped = self.just_dropped, False
        return repeated and not dropped

    def drop(self, b: BattleRecord, visit: int, info: LogVisit) -> bool:
        """True when this visit must end without a decision: the panel never opened and the action screen left."""
        if info.stop_reason != PANEL_NOT_OPEN or info.rows:
            return False
        obs, _ = self.phone.observe("log_check")
        key = (b.battle_id, b.last_turn)
        if obs.screen in STILL_CHOOSING or self.dropped_at == key:
            log.warning("decision_without_log", battle=b.index, visit=visit, screen=str(obs.screen),
                        last_turn=b.last_turn, dropped_before=self.dropped_at == key)  # fmt: skip
            return False
        self.dropped_at, self.just_dropped = key, True
        log.warning("action_screen_left", battle=b.index, visit=visit, screen=str(obs.screen), last_turn=b.last_turn)
        b.log.note("visit_dropped", f"visit {visit}: no log panel and the action screen left", visit=visit)
        return True

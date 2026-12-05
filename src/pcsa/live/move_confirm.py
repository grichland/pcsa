"""The move list back over our move in the same turn: a confirming tap that did not register, or a refusal.

Two taps choose a move that is not the focused row (the first focuses it, the second uses it). When the second does
not register, the list stays up with our row focused and the game says nothing (run 20261203-033051-tower: Ice Beam
focused, no message, then taken for a refusal and Surf used instead). A refusal comes with a message ("Charizard
can't use its sealed Flamethrower!", run 20261203-025307-tower) and keeps the back-out and the refused retry.
Only the current turn's decision is completed: any battle message since our taps, or a list after the turn's end,
means the list is not ours (a later turn's list with the same row focused).
"""

from __future__ import annotations

from pcsa.common import log
from pcsa.common.types import Observation, Screen

RETAP_SETTLE_S = 2.5  # a retap shows a frame later: run 20261203-093959-tower tapped twice 1 s apart


def finish_move(s, obs: Observation) -> bool:
    """Tap our chosen row once more when it is the focused one and the game said nothing; True when tapped, or when
    a retap is still settling."""
    b = s.battle
    if b is None or b.finished or obs.screen != Screen.MOVES:
        return False
    last = b.last_action or {}
    label = str(last.get("label") or "")
    if "move" not in label:
        return False
    row = int(label.rsplit("move", 1)[1])
    if obs.fields.get("focused_row") != row or not taps_pending(s, last):
        return False  # another row; or a refusal, a turn played since our taps, or a later turn's list
    now = s.clock.now()
    if now - getattr(b, "retap_at", -RETAP_SETTLE_S) < RETAP_SETTLE_S:
        return True  # the last retap has not shown yet: wait, neither tap again nor back out
    b.retap_at = now
    log.warning("move_confirm_retap", battle=b.index, row=row)
    s.execute([s.phone.executor.point("move_rows", row, f"move_rows{row}_confirm")], Screen.MOVES, obs)
    return True


def taps_pending(s, last: dict) -> bool:
    """The last decision's taps can still be the ones on screen: no battle message since them, its turn not over."""
    turns = getattr(s, "turns", None)
    reader = getattr(turns, "midturn", None) if turns is not None else None
    messages = reader.since(turns.submitted_at) if turns is not None and reader is not None else []
    return not messages and s.clock.now() <= last.get("until", float("inf"))

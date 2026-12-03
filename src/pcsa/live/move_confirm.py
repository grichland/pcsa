"""The move list back over our move in the same turn: a confirming tap that did not register, or a refusal.

Two taps choose a move that is not the focused row (the first focuses it, the second uses it). When the second does
not register, the list stays up with our row focused and the game says nothing (run 20261203-033051-tower: Ice Beam
focused, no message, then taken for a refusal and Surf used instead). A refusal comes with a message ("Charizard
can't use its sealed Flamethrower!", run 20261203-025307-tower) and keeps the back-out and the refused retry.
"""

from __future__ import annotations

import re

from pcsa.common import log
from pcsa.common.types import Observation, Screen

RETAP_SETTLE_S = 2.5  # a retap shows a frame later: run 20261203-093959-tower tapped twice 1 s apart
REFUSAL = re.compile(r"can.?t use|cannot use|no pp|is disabled|sealed|torment|won.?t", re.IGNORECASE)


def finish_move(s, obs: Observation) -> bool:
    """Tap our chosen row once more when it is the focused one and the game said nothing; True when tapped, or when
    a retap is still settling."""
    b = s.battle
    if b is None or b.finished or obs.screen != Screen.MOVES:
        return False
    label = str((b.last_action or {}).get("label") or "")
    if "move" not in label:
        return False
    row = int(label.rsplit("move", 1)[1])
    if obs.fields.get("focused_row") != row:
        return False
    turns = getattr(s, "turns", None)
    reader = getattr(turns, "midturn", None) if turns is not None else None
    messages = [m.text for m in reader.since(turns.submitted_at)] if turns is not None and reader is not None else []
    if any(REFUSAL.search(text) for text in messages):
        return False
    now = s.clock.now()
    if now - getattr(b, "retap_at", -RETAP_SETTLE_S) < RETAP_SETTLE_S:
        return True  # the last retap has not shown yet: wait, neither tap again nor back out
    b.retap_at = now
    log.warning("move_confirm_retap", battle=b.index, row=row, messages=messages)
    s.execute([s.phone.executor.point("move_rows", row, f"move_rows{row}_confirm")], Screen.MOVES, obs)
    return True

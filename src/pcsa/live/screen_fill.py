"""Safety nets for `screen_messages` (live/battle_events.py) when the mid-turn reader lost a send-out message: the
message box is read during the send-out animation, and three times it was not (runs 20261204-150507-run battle-1
turn 7, -151740-run battle-3 turn 3, -153645-run battle-3 turn 2), so CG got events naming a Pokémon it did not have
on the field and left them out.

- Ours: a message naming one of ours other than the one on the field means it came in ("Greninja fainted!" after
  "Azumarill, come back!" with "Go! Greninja!" lost). In singles only the active is named, so its `enter` is added
  right after our "come back!" when that was read, else before the message naming it.
- Theirs: after "withdrew X!" with no "sent out Y!" read, CG has no opposing Pokémon on the field; the events naming
  one are dropped (the log's rows come later anyway).
"""

from __future__ import annotations

from pcsa.events.live_ids import base_id

LEAVES = ("withdraw", "enter")  # these name the Pokémon leaving or coming in, not the one already in


def fill(events: list[dict], own_active: str | None) -> tuple[list[dict], list[dict]]:
    """The screen's events with our lost switch-ins added, and the opposing events dropped (returned second)."""
    out: list[dict] = []
    dropped: list[dict] = []
    own, opp_gone = own_active, False
    left_at: int | None = None  # where our "come back!" went in `out`: the lost "Go!" came right after it
    for event in events:
        side, kind, mon = event.get("side"), event.get("k"), event.get("mon")
        if side == "opp":
            if kind == "withdraw":
                opp_gone = True
            elif kind == "enter":
                opp_gone = False
            elif opp_gone and mon:
                dropped.append(event)
                continue
        elif side == "own" and mon:
            if kind == "enter":
                own, left_at = mon, None
            elif kind == "withdraw":
                own, left_at = None, len(out) + 1
            elif own is None or base_id(own) != base_id(mon):
                at = len(out) if left_at is None else left_at
                out.insert(at, {"k": "enter", "side": "own", "mon": mon})
                own, left_at = mon, None
        out.append(event)
    return out, dropped

"""Safety nets for `screen_messages` (live/battle_events.py) when the mid-turn reader lost a send-out message: the
message box is read during the send-out animation, and three times it was not (runs 20261204-150507-run battle-1
turn 7, -151740-run battle-3 turn 3, -153645-run battle-3 turn 2), so CG got events naming a Pokémon it did not have
on the field and left them out.

- Ours: a message naming one of ours other than the one on the field means it came in ("Greninja fainted!" after
  "Azumarill, come back!" with "Go! Greninja!" lost). In singles only the active is named, so its `enter` is added
  right after our "come back!" when that was read, else before the message naming it.
- Theirs: after "withdrew X!" with no "sent out Y!" read, CG has no opposing Pokémon on the field; the events naming
  one are dropped (the log's rows come later anyway).
- Our withdraw: our `enter` (read or added) while our active was neither withdrawn nor fainted in the messages means
  its withdraw was lost (run 20261204-171101-run battle-1 turn 3: U-turn and "Greninja went back to!" unread, "Go!
  Pelipper!" read after our pivot answer; CG left the lone enter out). It is added before the enter, a pivot when
  one of our replacement answers this turn sent the newcomer in.
"""

from __future__ import annotations

from dataclasses import dataclass

from pcsa.events.live_ids import base_id

LEAVES = ("withdraw", "enter")  # these name the Pokémon leaving or coming in, not the one already in


def fill(events: list[dict], own_active: str | None, answers: tuple[str, ...] = ()) -> tuple[list[dict], list[dict]]:
    """The screen's events with our lost switch-ins and withdraws added, and the opposing events dropped (returned
    second). `answers`: the Pokémon our replacement answers sent in this turn."""
    out: list[dict] = []
    dropped: list[dict] = []
    own, opp_gone = _Own(own_active, answers), False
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
            own.step(event, out)
        out.append(event)
    return out, dropped


@dataclass
class _Own:
    """Our side through the messages: who is in, and what the reader lost to add before `event`."""

    active: str | None
    answers: tuple[str, ...]
    left_at: int | None = None  # where our "come back!" went in `out`: the lost "Go!" came right after it

    def step(self, event: dict, out: list[dict]) -> None:
        kind, mon = event["k"], event["mon"]
        own = self.active
        if kind == "enter":
            if own is not None and base_id(own) != base_id(mon) and not event.get("forced"):
                out.append(self._withdraw(own, mon))
            self.active, self.left_at = mon, None
        elif kind == "withdraw":
            self.active, self.left_at = None, len(out) + 1
        elif kind == "faint" and own is not None and base_id(own) == base_id(mon):
            self.active = None  # its replacement comes in with no withdraw
        elif own is None or base_id(own) != base_id(mon):
            at = len(out) if self.left_at is None else self.left_at
            lost = [] if own is None else [self._withdraw(own, mon)]
            out[at:at] = [*lost, {"k": "enter", "side": "own", "mon": mon}]
            self.active, self.left_at = mon, None

    def _withdraw(self, own: str, newcomer: str) -> dict:
        """Our active's lost withdraw before `newcomer` came in: a pivot when one of our replacement answers sent
        it."""
        pivot = any(base_id(a) == base_id(newcomer) for a in self.answers)
        return {"k": "withdraw", "side": "own", "mon": own, **({"pivot": True} if pivot else {})}

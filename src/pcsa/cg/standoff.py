"""Leaving a stand-off (cg.standoff_turns, cg.standoff_lead): once our active has stayed in for `standoff_turns`
turns in a row, a switch or pivot that CG scores within `standoff_lead` of its own choice is played in its place.

Live results, 1,363 battles to 17 Dec 2026: with our active already in five or more turns and a switch within 0.2
of the attack, attacking again won 35% of 109 battles where the search expected 43%; the switch was expected to win
41%, and the switches really made out of such spots met their expectation. Earlier in a stay, and when the attack
leads the switch by more, the attack does as well as it is scored. Only an order CG searched in full is chosen.

Drowsy (cg.standoff_drowsy_lead): an active that Yawn will put to sleep at the end of the turn leaves at once when a
switch or pivot scores within `standoff_drowsy_lead`. Live results, 11 to 18 Dec 2026: staying in drowsy with a
switch within 0.25 won 27% of 37 battles where the search expected 59%; switching out of Yawn won 41% of 32 where it
expected 52%. The scorer rates the sleeping turns that follow as if nothing were lost."""

from __future__ import annotations

from pcsa.cg import read_reply

PIVOTS = frozenset(
    {"uturn", "voltswitch", "flipturn", "partingshot", "teleport", "batonpass", "chillyreception", "shedtail"}
)


def leaves(order: dict) -> bool:
    """Whether the order takes our active off the field: a switch or a pivoting move."""
    return order.get("kind") == "switch" or order.get("move") in PIVOTS


def _active(notes: dict) -> dict:
    return next((mon for mon in (notes.get("view") or {}).get("own") or () if mon.get("active")), {})


def active(notes: dict) -> str | None:
    """The species of our active in CG's view of the turn."""
    return _active(notes).get("species")


def drowsy(notes: dict) -> bool:
    """Whether our active falls asleep at the end of this turn if it stays in (Yawn pending)."""
    return "yawn" in (_active(notes).get("effects") or ())


def turns_in(earlier: list[dict], species: str) -> int:
    """How many turns in a row `species` has stayed in, by CG's earlier replies of the battle in their order."""
    count = 0
    for reply in reversed(earlier):
        notes = reply.get("notes") or {}
        if notes.get("kind") != "turn":
            continue  # a replacement after a faint: the next turn's active shows what came in
        if active(notes) != species or leaves(reply.get("order") or {}):
            break
        count += 1
    return count


def leave(
    reply: dict,
    earlier: list[dict],
    turns: int | None,
    lead: float,
    min_hp: float = 0.0,
    drowsy_lead: float | None = None,
) -> dict:
    """CG's reply with the order that leaves the stand-off, and `standoff` in its notes; else the reply.

    An active under `min_hp` of its HP stays in: a healthy teammate would take the hit to save very little.
    A drowsy active leaves on any turn, when a switch or pivot is within `drowsy_lead` (None: no such rule)."""
    notes, order = reply.get("notes") or {}, reply.get("order") or {}
    search = notes.get("search") or {}
    actions = search.get("actions") or []
    species = active(notes)
    if notes.get("kind") != "turn" or species is None or leaves(order):
        return reply
    stayed = turns_in(earlier, species)
    sleepy = drowsy_lead is not None and drowsy(notes)
    long = turns is not None and stayed >= turns
    if not sleepy and not long:
        return reply
    within = max(drowsy_lead if sleepy else 0.0, lead if long else 0.0)
    if (_active(notes).get("hp") or 0.0) < min_hp:
        return reply
    if any(a.get("score") is None for a in actions):
        return reply
    mine = next((i for i, a in enumerate(actions) if a.get("order") == order), None)
    if mine is None:
        return reply
    full = read_reply.searched(search, len(actions))
    out = [i for i, a in enumerate(actions) if full[i] and leaves(a.get("order") or {})]
    if not out:
        return reply
    best = max(out, key=lambda i: actions[i]["score"])
    behind = float(actions[mine]["score"] - actions[best]["score"])
    if behind > within:
        return reply
    played = actions[best]["order"]
    left = {"cg": order, "played": played, "turns_in": stayed, "behind": round(behind, 4)}
    if sleepy:
        left["drowsy"] = True
    return {**reply, "order": played, "notes": {**notes, "standoff": left}}

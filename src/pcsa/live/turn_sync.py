"""Keeping the battle record in step with what the phone shows: the active member, faints, the party order."""

from __future__ import annotations

import re

from pcsa.common import log
from pcsa.run.battle_state import BattleRecord, same_name, same_name_in


def leaving_slot(b: BattleRecord, party: tuple) -> int | None:
    """The slot of our active when it leaves the field alive (else None: a faint replacement)."""
    if not b.names:
        return None
    active = b.visible_order[0]
    alive = any(same_name(m.name, b.names[active]) and not m.fainted for m in party)
    return active if alive else None


OWN_ENTRY = re.compile(r"go!\s*(.+?)\s*!", re.IGNORECASE)  # "Go! Golisopod!": ours only (theirs: "X sent out Y!")
ALREADY_BATTLING = re.compile(r"alread\w{0,2}battl")  # read as "Golisopod is alreadbattling!" (spaces taken out)


def book_entry_read(b: BattleRecord, messages: list[str], answers: tuple[str, ...]) -> bool:
    """The turn's last "Go! X!" names another member than the booked active, and X is not one of our replacement
    answers: X came in by a switch pcsa did not book (run 20261207-211628-run battle 1 turn 11: the game switched
    Dragonite out for Golisopod, pcsa had ordered a move, and the pivot replacement that followed was offered
    without Dragonite). Books X as the active; True when it did."""
    names = [found[1] for text in messages if (found := OWN_ENTRY.fullmatch(text.strip()))]
    slot = b.slot_of(names[-1]) if names and b.names else None
    if slot is None or slot == b.visible_order[0] or any(same_name(names[-1], answer) for answer in answers):
        return False
    log.warning("unbooked_switch", battle=b.index, booked=b.names[b.visible_order[0]], entered=b.names[slot])
    b.record_switch(slot)
    return True


def already_battling(messages: list[str]) -> str | None:
    """The game's refusal of a replacement tap, "<name> is already battling!", among `messages` (as read: letters
    and spaces may be lost); None when it is not there."""
    return next((text for text in messages if ALREADY_BATTLING.search(re.sub(r"\s+", "", text.lower()))), None)


def undo_unregistered_swap(b: BattleRecord, repeated: bool) -> None:
    """A replacement screen that came back: the last tap did not register, so the member it sent in never left the
    bench and is not the one leaving (run 20261205-014827, battle 49). Undoes the order swap that tap booked."""
    row = b.forced_choice.pop("swapped", None) if repeated and b.forced_choice else None
    if row is not None:
        b.visible_order[0], b.visible_order[row] = b.visible_order[row], b.visible_order[0]


def check_identity(b: BattleRecord, active: str | None) -> bool:
    """True when the screen named another active member than the bookkeeping (which is then resynced)."""
    expected = b.names[b.visible_order[0]] if b.names else None
    if not (expected and active) or same_name(expected, active):
        return False
    slot = b.slot_of(active)
    rows = b.log.turns.get(b.last_turn, []) if b.last_turn else []
    explained = slot is not None and any(
        same_name_in(row, b.names[slot]) and re.search(r"dragged out|go!|sent out|was forced", row, re.I)
        for row in rows
    )
    if slot is not None:
        b.record_switch(slot)
    log.event("identity_resync", battle=b.index, expected=expected, observed=active, explained=explained)
    return True


def faints_from_log(b: BattleRecord) -> None:
    for turn, rows in b.log.turns.items():
        for text in rows:
            match = re.fullmatch(r"(?:Fainted:\s*)?(?!The opposing)(.+?) fainted!", text.strip())
            slot = b.slot_of(match[1]) if match else None
            if slot is not None and slot not in b.fainted:
                b.fainted.add(slot)
                log.event("fainted_from_log", battle=b.index, slot=slot, turn=turn)


def resync_party(b: BattleRecord, party) -> None:
    """The party order and faints from the rows of a party or replacement screen."""
    slots = [b.slot_of(m.name) for m in party]
    if None not in slots and sorted(slots) == [0, 1, 2]:  # type: ignore[type-var]
        if slots != b.visible_order:
            log.event("order_resync", battle=b.index, before=list(b.visible_order), after=slots)
        b.visible_order = slots  # type: ignore[assignment]
    if party and all(m.fainted for m in party):
        log.warning("party_all_fainted_ignored", battle=b.index)  # a battle still going has a member standing
        return
    for m in party:
        slot = b.slot_of(m.name)
        if slot is None and m.row < len(b.visible_order):
            slot = b.visible_order[m.row]
        if m.fainted and slot is not None:
            b.fainted.add(slot)
    b.observed["party_names"] = [m.name for m in party]

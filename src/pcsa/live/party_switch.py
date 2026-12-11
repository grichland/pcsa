"""A switch from the action screen: open the party, find the member by name on screen, tap it, check it went in.

The row is read from the party screen itself: the game's order differs between the party and replacement screens.
A party screen still up after Switch In is tried once more. Right after the Pokemon tap a "forced" reading is the
party screen still sliding in (rows up, Back not yet drawn; run 20261204-162114-run battle 4 frame 00651): the game
asks for no replacement between our action screen and our own tap, so the screen is read again. When only battle
messages follow the Pokemon tap, the menu never opened: the turn was already resolving (run 20261207-211628-run
battle 1 turn 12), which is reported as such and not as a party screen that stayed up.
"""

from __future__ import annotations

from pcsa.common import log
from pcsa.common.types import Screen
from pcsa.live import move_list
from pcsa.live.taps import ExecResult
from pcsa.live.turn_sync import resync_party
from pcsa.run.battle_state import BattleRecord, same_name

SWITCH_ATTEMPTS = 2  # the party taps, and once more when still up after Switch In
OPENING_POLLS = 3  # reads of a party screen still opening (classified forced: no Back yet)


def target_row(b: BattleRecord, party, slot: int) -> int | None:
    """The visible row of the member in `slot`, standing, as the party screen lists it; None when not readable."""
    name = b.names[slot] if slot < len(b.names) else None
    rows = [m.row for m in party if name and same_name(m.name, name) and not m.fainted]
    return rows[0] if len(rows) == 1 else None


def _merge(total: ExecResult, part: ExecResult) -> None:
    total.taps += part.taps
    total.first_tap_at = total.first_tap_at if total.first_tap_at is not None else part.first_tap_at
    total.last_tap_at = part.last_tap_at if part.last_tap_at is not None else total.last_tap_at
    total.error = total.error or part.error


OPENING = (Screen.FORCED, Screen.WAIT, Screen.TRANSITION)  # the party menu not drawn yet


def _opened(pipeline, b: BattleRecord, slot: int):
    """The screen after the Pokemon tap, read again while the party menu is still on its way: party rows without
    Back, or the battle field behind it (run 20261204-201308-run battle 6: a "battle HUD clocks" wait read first was
    taken as the switch done; the menu came up 11 s later as a stray). Second: the readings ended on the battle
    field with the turn's battle messages running (the menu will not come)."""
    obs, _ = pipeline.phone.observe("switch")
    resolving = move_list.resolving(pipeline, obs)
    for _ in range(OPENING_POLLS):
        if obs.screen not in OPENING:
            break
        log.event("party_opening", battle=b.index, slot=slot)
        pipeline.clock.sleep(pipeline.cfg.timing.party_settle_s)
        obs, _ = pipeline.phone.observe("switch")
        resolving = resolving or move_list.resolving(pipeline, obs)
    return obs, resolving and obs.screen in (Screen.WAIT, Screen.TRANSITION)


def switch(pipeline, b: BattleRecord, slot: int) -> tuple[ExecResult, bool]:
    """Pokémon -> read the party -> the target's row -> Switch In -> the party screen must be gone."""
    phone, clock, timing = pipeline.phone, pipeline.clock, pipeline.cfg.timing
    executor, device = phone.executor, phone.device
    result = executor.execute([executor.point("pokemon")], Screen.ACTION, device, clock, 0.0)
    clock.sleep(timing.party_settle_s)
    obs, resolving = _opened(pipeline, b, slot)
    if resolving:  # battle messages and no menu: the choice was made before our tap; counted across runs by its event
        log.warning(
            "turn_already_resolving", battle=b.index, before="the Pokemon tap", slot=slot, screen=str(obs.screen)
        )
        result.error = move_list.ALREADY_RESOLVING + "the Pokemon tap"
        return result, False
    if obs.screen in OPENING:  # never settled: tap nothing, the session reads the screen again
        log.warning("party_not_settled", battle=b.index, slot=slot, screen=str(obs.screen))
        return result, False
    if obs.screen == Screen.ACTION:  # the tap did not take: the blind plan from the tracked order
        log.warning("party_not_opened", battle=b.index, slot=slot)
        blind = executor.plan_switch(b.visible_order.index(slot))
        _merge(result, executor.execute(blind, Screen.ACTION, device, clock, timing.inter_tap_s))
        return result, True
    for attempt in range(1, SWITCH_ATTEMPTS + 1):
        if obs.screen != Screen.PARTY:
            return result, True
        party = tuple(obs.fields.get("party", ()))
        resync_party(b, party)
        row = target_row(b, party, slot)
        if row is None:  # name unread: fall back to the tracked order
            guess = b.visible_order.index(slot)
            shown = next((m for m in party if m.row == guess), None)
            row = guess if shown is not None and shown.name is None and not shown.fainted else None
        if row is None or row == 0:
            log.warning("switch_target_not_on_party", battle=b.index, slot=slot, rows=[m.name for m in party])
            break
        plan = executor.plan_party_switch(row, obs.fields.get("focused_row"))
        _merge(result, executor.execute(plan, Screen.PARTY, device, clock, timing.inter_tap_s))
        clock.sleep(timing.party_settle_s)
        obs, _ = phone.observe("switch")
        if obs.screen == Screen.PARTY:
            log.warning("switch_not_taken", battle=b.index, slot=slot, row=row, attempt=attempt)
    if obs.screen != Screen.PARTY:
        return result, True
    phone.navigator.back_out(obs)
    return result, False

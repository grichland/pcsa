# Requests to Champions Gym: four LIVE contract gaps (2 Dec 2026)

From pcsa, playing Ranked Singles under Reg M-D (version 1.3.0) on Champions Gym 0.9.0.dev0, LIVE contract 0.9.
Each needs a decision and a change on CG's side; pcsa is ready for each and changes one setting or one line when
CG supports it.

**Status, 3 Dec 2026: all four are answered by Champions Gym 0.9.0.dev3 (LIVE contract 0.10), and pcsa uses them.** The sections below are kept as they were sent.
- A: pcsa sends the turn's battle messages as a `screen_messages` message ahead of the replace request (`live/battle_events.py: screen_messages`, on with `cg.mid_turn_events`), never as events. CG answers from a provisional copy of its Battle and drops the copy when the turn's log rows arrive. One change from the proposal: a faint of a Pokémon the Battle holds at full HP is not a conflict (HP rows are never shown as messages); a faint is a conflict only when that Pokémon is not on the field.
- B: "A critical hit!" is sent as `{"k":"crit"}`. CG records it on the move above it and uses it for nothing yet.
- C: "cut its own HP and maximized its Attack!" and "maxed its Attack!" are sent as a `boost` with `"to": 6`.
- D: nothing changed in pcsa. A listed move barred by Disable, Encore, Taunt, Torment, Imprison or a Choice lock is no longer an anomaly; the reply names it in `notes.screen_offer_barred`, kept in the decision record.

## A. Battle messages read mid-turn, before a replacement

### What pcsa can now read

pcsa captures the phone through scrcpy (15 frames a second) and reads each battle message as it is shown,
between our action and the next screen (`live/midturn.py`): "Azumarill used Play Rough!", "The opposing
Golisopod used Gunk Shot!", "It's super effective!", "Azumarill fainted!", "The opposing Hawlucha used Body
Press!", "Go! Steelix!". Measured on live battles: read at OCR confidence 0.93 to 0.998, in the game's order.

The point is the forced replacement (after a faint, or a pivot move such as U-turn or Volt Switch). The
replacement screen has no View Log, so today CG answers the replace request without the turn's rows: it does
not know what fainted, which move did it, or what came in after the opposing pivot. The messages say so before
the decision is taken.

### Why pcsa cannot send them today

LIVE section 2 (replace requests): "when the log is not read on the replacement screen, as soon as that screen
shows: the rows of the turn then come after the answer, in their own order". Rule 9: "Events are sent in the
order the game showed them". The on-screen messages are part of a turn only (the log also has HP rows, which are
never shown as messages), so any event sent early puts the log's earlier rows behind it.

What happened when pcsa tried (run `20261202-192740-tower`, battle 1, turn 1). The log page:

```
[Move]    Azumarill used Play Rough!
[HP Lost] Golisopod's HP: 100% -> 56%
[Move]    The opposing Golisopod used Gunk Shot!
[HP Lost] Azumarill's HP: 207 -> 0
[Fainted] Azumarill fainted!
```

pcsa sent `{"k":"faint","side":"own","mon":"azumarill"}` with the replace request; the page came at the next
action screen and its earlier rows followed the faint. CG reported `own azumarill is not active` (at event 5, the
`move` row) and before that, in run `20261202-181426-tower`, `own azumarill HP was 0 by the Battle, 51.69 by the
row`. pcsa has therefore turned the feature off (`cg.mid_turn_events: false`) and records the messages with each
replacement decision (`mid_turn_messages` in the run's events) instead.

(Now: `cg.mid_turn_events` is on again in `config/agent.yaml`, since CG 0.9.0.dev3 answered this request; see the
status at the top.)

### Proposal

A provisional message, separate from the event list, so the event list keeps the log's order:

```
{"v":"0.10", "battle": TAG, "type":"screen_messages", "turn": N,
 "events": [ {"k":"move","side":"own","mon":"azumarill","move":"playrough"},
             {"k":"move","side":"opp","mon":"golisopod","move":"gunkshot"},
             {"k":"result","how":"super"},
             {"k":"faint","side":"own","mon":"azumarill"} ]}
```

- Sent at most before a replace request of turn N, with every message read so far in turn N, converted exactly as
  log rows are (the same `events/live` converter; no HP rows, because the game shows none as messages).
- CG applies them to a copy of the Battle for the requests it answers while they stand, and does not add them to
  the event list.
- The turn's rows, when they come in the event list (after the answer, in their own order, as today), replace the
  provisional ones: CG drops the `screen_messages` of turn N once any row of turn N arrives, or at the `turn` event
  N+1.
- A restart rebuilds as today: the `screen_messages` sit in the message list at their places and are superseded the
  same way.
- If a provisional event conflicts with the Battle (for example a faint of a Pokémon CG holds at full HP), CG reports
  an anomaly and ignores that event; the log rows decide.

Alternatives considered: re-sending a turn's rows after early events (breaks "one row, one event"); dropping the log
rows that the screen already gave (loses the HP rows and their order: tried, it gave the HP anomaly above); a
`from: "screen"` field on ordinary events (puts out-of-order events into the permanent list).

pcsa side when this exists: `cg.mid_turn_events: true` and a `screen_messages` message instead of the early events
in `live/battle_events.from_messages` (a few lines). The reader, its OCR and its filtering already run in every
battle.

## B. Critical hits are now in the log

LIVE section 5, rule 17 ("Critical hits. Not derived. The log has no row for them") and section 6 ("no event
carries: a critical hit") were true before version 1.3.0. Since 1.3.0 the log writes **"A critical hit!"** as its
own nameless row after the hit:

```
[Move]    The opposing Arcanine used Flame Charge!
[HP Lost] Steelix's HP: 182 -> 120
[-]       It's super effective!
[-]       A critical hit!
[-]       The opposing Arcanine's Speed rose!
```

(run `20261202-190258-tower`, battle 1, turn 3; and twice in run `20261202-190854-tower`.)

pcsa reads the row and, as LIVE has no event for it, sends it as `unread` with the category
`critical hit: no LIVE event` (rule 4: every row is mapped, never dropped). Each crit therefore shows as a controller
bug in CG's counts.

### Proposal

A nameless event `{"k": "crit"}`, linked by the builder like `result` and `hits` (section 5, rule 1: it belongs to
the move before it). It would let CG stop treating the damage of a critical hit as evidence about the defender's
bulk or the attacker's item, and let the estimator see it. Rule 17 and section 6 change accordingly; the
`live_check` field list gains `crit`.

pcsa side when this exists: `events/live.py` sends `{"k": "crit"}` instead of the `unread` (one line) and
`events/live_check.py` allows it.

## C. A stat set to its maximum (Belly Drum)

The game writes Belly Drum as the move, the HP row, and one nameless row, with no stat row after it (run
`20261202-204844-tower`, battle 1, turn 9):

```
[Move]    Azumarill used Belly Drum!
[HP Lost] Azumarill's HP: 124 -> 21
[-]       Azumarill cut its own HP and maximized its Attack!
```

LIVE's `boost` carries a signed change (`by`), and pcsa does not know the stage before the row, so it cannot
write the change without guessing; it sends the row as `unread` with the category
`stat maximized: no LIVE event`.

### Proposal

Either a `boost` with `"to": 6` in place of `by` (a stage set, not a change; the same would fit Anger Point's
"maxed its Attack" if the game writes it), or a statement that CG applies Belly Drum's +6 from the `move` event
and the row may be dropped. pcsa side: one line in `events/live.py`.

## D. Torment, Disable, Imprison and a Choice lock are not marked on the move list (a note, no change asked of pcsa)

Run `20261202-214647-tower`, battle 1, turn 6: Charizard was tormented ("Charizard was subjected to torment!",
sent as `volatile` `torment`) and had used Flare Blitz. The game's move list showed Flare Blitz like any other move
(not greyed, PP 13/16), so pcsa's `screen_offer` listed all four moves and CG noted "screen_offer move flareblitz not
in the legal set". CG's legal set was right by the rules and its answer (Outrage) was played. What the game does if
the tormented move is tapped is not known to pcsa (not tried); until it is, the `screen_offer` keeps reporting the
screen as shown, and CG may want to treat this disagreement as expected under Torment rather than as an anomaly.

The same with Disable: run `20261202-233452-tower`, turn 2, Gengar's Cursed Body disabled Steelix's Earthquake
("Steelix's Earthquake was disabled!", sent as `volatile` `disable`); the move list showed Earthquake as usual (PP 11/12,
no grey), the `screen_offer` listed it, and CG noted "screen_offer move earthquake not in the legal set" and played
Heavy Slam.

Imprison and a Choice item, run `20261203-025307-tower` (CG 0.9.0.dev1, lookahead): the move list showed every move
of a Choice Band Zangoose locked into Close Combat and Charizard's Flamethrower sealed by an opposing Imprison, so the
`screen_offer` listed them and CG noted each as not in its legal set. When CG chose the sealed Flamethrower (turn 4,
the turn Imprison came), the game answered "Charizard can't use its sealed Flamethrower!" and reopened the move list;
pcsa sent the same turn again with `refused` naming Flamethrower, and CG chose Weather Ball.

Taunt, run `20261203-145148-tower`, turns 2 and 3: the opposing Corviknight's Taunt came before our Iron Defense ("Corviknight
can't use Iron Defense after the taunt!"); on turn 3 the move list showed Roost and Iron Defense as usual (not greyed),
the `screen_offer` listed them, and CG noted both as not in its legal set and chose Body Press.

Encore, run `20261203-153116-tower`: under Sableye's Encore the move list showed all four moves as usual, and CG noted
the ones outside the Encore as not in its legal set (turns 4 to 17). On turn 15 the Encore came first in the turn
("Empoleon must do an encore!"), so the game used Flash Cannon in place of the Surf pcsa had tapped; CG corrected its
record from the log ("own flashcannon used: our choice ... surf ... corrected").

## Context

- pcsa's review of every M-D change, the phone and the sprite network: `docs/reg-md.md`.
- Showdown's battle messages of the M-D pool, mapped by hand to LIVE events before the game showed them, with
  the 54 effect and reason values LIVE.md does not list yet: `docs/showdown-wordings.md`.
- Other wordings recorded on the phone on 2 Dec 2026 that CG's phone conversion (`tools/phone/convert.py`) may want:
  Meteor Beam's charge "{MON} is overflowing with space power!", Thunder Cage "{SOURCE} trapped {POKEMON}!" (as
  Showdown writes it), Magma Storm "{POKEMON} became trapped by swirling magma!", Slow Start "{POKEMON} is slow to
  get going!" (Showdown: "can't get it going"), the 4x hit "It's extremely effective!", Torment "{POKEMON} was
  subjected to torment!" and a Lum Berry curing confusion "{POKEMON}'s {ITEM} snapped it out of its confusion!"
  (both as Showdown writes them, but missing from the phone-log inventory).

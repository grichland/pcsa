# Regulation M-D and the moto g play (2 Dec 2026)

Pokémon Champions 1.3.0 (Regulation M-D, live 2 Dec 2026) replaces M-C completely. This page says what pcsa
already does for it, what waits for Champions Gym's M-D wheel, and what is still unknown. CG's own plan is
`docs/reg-md-plan.md` in Champions Gym.

## The new phone

| | Old | New |
|---|---|---|
| Model (`ro.product.model`) | SM-S948U1 | moto g play - 2026 |
| Frame | 2340 x 1080 | 1604 x 720 (physical size; frames are not scaled) |
| Profile | `config/devices/SM-S948U1.yaml` (full frame) | `config/devices/moto_g_play_-_2026.yaml`: viewport x 22, w 1560, h 720 |
| Screenshot (`adb screencap`) | | 0.5-2.0 s |
| scrcpy stream (`device.capture: scrcpy`) | | 15 frames a second, newest frame in under 0.01 ms |

How the game lays out the wider frame, measured on 1,248 screenshots of real play (`phone-control/games`):

- Menus and dialogs are drawn in a centred 1560 x 720 viewport: Begin Matchmaking, Continue / Quit Battling,
  Edit Team, Done, Preparing for Battle and Communicating land within 0-7 reference px of the old phone's
  positions through that viewport (stretching the whole frame misses by 10-20 px). This is what `pcsa calibrate`
  proposes; the profile was made by its `calibrate()` from three saved lobby screenshots.
- The battle HUD is anchored to the screen edges: View Log and Battle Info fit the viewport, but Fight, Pokémon,
  the opposing plate, its HP and timer sit about 45 native px (68 reference px) further right. The rules' boxes
  are wide enough and labelled controls are located by OCR, so screens are still named; the configured
  rectangles are fallbacks only.
- Team selection: the six opponent sprite boxes (`phone/sprites.OPPONENT_BOXES`) sit on the cards through the
  viewport; preview reads score 0.94-0.99.

Fixed for the new phone: the log collector cropped frames without the viewport (`live/log_collector.py`), so on
any phone whose viewport is not the whole frame it saw no scrollbar and read only the bottom of each turn's
page. New screens of version 1.3.0: tutorial pages with an "N/M" counter ("Ranked Battles 1/5", "Selection
Support 1/4"; `phone/screens._tutorial`: the next-page arrow, then Close). The Selection Support pages picture
team selection and were taken for it.

The log's scrollbar thumb stops at reference y 150 at the top of a page, 16 px below the strip's top (134), so
no view counted as the page top and almost every turn was sent with a `gap` of rows (run
`20261202-202826-tower`: turns 1-2 and 4-7). The profile's `log_track_top: 16` sets where the track starts. The
old phone shows the same since the restyle (thumb at 134 until 1 Dec, 150 on 4 Dec), so its profile sets 16 too.
The MOVE TIME box over the log made a row unreadable on a page read once (a back-paged turn): the collector now
waits up to four captures for the box to go before it takes a view, and a blank reading is no longer a row.

## The old phone after the restyle (run `20261204-222454-run`)

The game's buttons became rounded pills and several moved 13-18 px. Every tap region was measured against the
run's frames (the pills' fill, the round buttons from their centre, the Mega icon and the log's arrow glyphs from
their bright pixels). `config/devices/SM-S948U1.yaml` now overrides the ones that were not at least 8 px inside
their control: Fight, Pokémon, View Log, Mega, the move list's Back and Move Info, the log's Back and arrows, the
party's Back, Done on team selection, and the menus' Back. The battle's exit pill moved to x 183-332, y 36-83:
a battle-only forbidden circle covers it, beside screen.yaml's. `tests/unit/test_device_profiles.py` repeats the
measurements on saved frames (local only) and checks that the moto g play resolves to the same pixels as before.
Regions whose screens the run never showed are unchanged: Switch In, the Move Info panel's Close, the rank-up
Close, and the menu tiles (tapped through OCR). `pcsa calibrate` keeps a profile's regions, forbidden circles,
`log_track_top` and their comments.

Reading: yellow log text ("A critical hit!") is in the text mask now, in the message column left of the MOVE TIME
digits only; a full row between separators where no text is seen stays in the view as a wildcard (`<no text>`,
an unread row if no frame reads it) instead of vanishing. An open log whose heading OCR missed is still named the
log (its lit header, Battle Info and Back), not a battle message.

## Done for M-D

- **Data** (`assets/game/cg/`): the STOPGAP tables gained CG's M-D rows (32 species, 10 moves, 12 items,
  Special Order) and the balance patch's accuracies, by `tools/data/stopgap_append.py --source <CG checkout>`;
  `tools/data/check_stopgap.py` then reports only the dump's notation for variable power (1 against CG's 0).
  The header's `appended` lists the rows and the Showdown commit they came from.
- **Names and vocabularies**: the log reader, scout and team-sheet vocabularies read these tables, so the new
  species, Megas, items, moves and Special Order are legal names (`tests/battle/test_reg_md.py`).
  `battle/names.py` maps "Tatsugiri Curly / Droopy / Stretchy Form".
- **Mega forms**: one Tatsugirinite makes three Megas. `game.fit_form` picks the Mega of the form
  (`mega_form_for_stone`, the move peek's Mega button); a Mega row names the form only when the Pokémon's id
  names it (a plain `tatsugiri` may be an unread form: CG resolves it, LIVE rule 13).
- **Choice Band and Specs** lock like the Scarf in the hints (`battle/hints.CHOICE_ITEMS`).
- **Sprites**: the references were rebuilt without retraining (network unchanged): the shipped views, plus a view
  at five sizes (44-72 px) of every Champions menu sprite and its shiny palette (Bulbagarden archive, 421 + 419
  icons; Porygon-Z, which the archive lacks, from Serebii's Champions icon; local only in `output/`), plus the new
  phone's 456 roster crops. Log decisions (`phone/sprites.log_decision`, `by_eye`): a match far ahead of every
  other species is taken below the calibrated score (0.65 with a margin of 0.15); forms of one species that tie give
  the species with `form_certain: false`; Mega Latias and Mega Latios, one sprite but for the eye (yellow / red;
  shiny grey-teal / orange), are settled by the eye's colour on a sprite at least 100 reference px wide, else
  answered `twin` with both names.

### Sprite measurements (2 Dec 2026)

Every query below is answered with the right species (and form, where measured); no query is answered wrongly and
none is left unknown or as a pair.

| Set (queries never among the references) | Preview | Log |
|---|---|---|
| The new phone's roster crops, every species and form (456) | 456 / 456, forms 456 / 456 | 456 / 456 top-1 and by the log decision |
| Real shiny palettes at in-game size (canvas 56 and 64 px; the game draws 43-64 px icons) | 326 / 326 | 419 / 419 (Mega Latias / Latios by the eye, drawn at log size) |
| Mega Latias / Mega Latios drawn at log size, 70-110 px, offsets 0-2 px, both palettes (324) | | 324 / 324 by the eye |
| Every menu sprite and shiny drawn on the opponent card's crimson (median and darkest card measured) at card size, through the preview path (642; canvas 96 and 112 px, sizes the references do not use) | 642 / 642 | |
| Real battle crops of the new phone's ranked runs (13 battles, re-read from the saved JPEG frames): opponents sent out among the preview reads; log rows with a sprite naming one species | 37 / 37 | 357 / 357 |

On the new phone the right species never scored below 0.677 on a log row, and another species never above 0.632.
A red sprite on the crimson preview card loses its body to the background in segmentation: a live Latias card was
read as Alcremie (run 20261202-190854). The preview references now include every sprite drawn on that crimson, sharp
and as a 720 px frame scaled up, so the reference loses its body the same way; the card then reads Latias. Each card
is also read without the light-streak filter (which strips pixels of the card's hue, a red sprite's body) and the
stronger read is kept: a Krookodile card went from Houndoom 0.51 to Krookodile 0.81.
The scripts are `output/newphone/refs_v2.py` (build and roster measure), `eval_decision.py`, `eval_shiny.py`,
`twin_eye.py` and `eval_runs.py`. Limits: the real-battle set is thirteen battles (it grows with every run); the Mega
Latias / Latios and shiny sets are the archive's art drawn at the game's sizes, not captures (no capture of either
exists yet); the trainer's held-out runs are not on this machine.

Sprites no image matcher can tell apart:

- **The three Mega Tatsugiri**: one icon shows all three; a shiny Alcremie is white in every cream. The species is
  matched, the form left uncertain: the form comes from the preview (Tatsugiri) or the battle.
- **Greninja and Greninja-Bond**: the Special Pokémon's sprite is Greninja's (mean pixel difference 8.7 of 255,
  cosine 0.96, the same as two Greninja crops). Proposal: our own by the team sheet's ability; the opponent's read
  as `greninja` until a Battle Bond row shows, then renamed like `events/forms.form_by_move` does for a move. Not
  yet built: the M-D wheel is needed to check how CG takes the rename.

Not retrained: the shipped network separates every species with these references, and the trainer's inputs (the
source indexes and the recorded runs) are not on this machine.

## Screenshots still needed

- A Mega Evolution of each new Mega in a battle (Latias, Latios, Heatran, Tatsugiri in each form): the battle-log
  sprite and the Mega row's wording.
- A battle-log page with each of these rows: Choice Band / Specs (if ever named), Assault Vest, Weakness Policy,
  Toxic Orb, Flame Orb, Adrenaline Orb, Mirror Herb, Water Compaction, Special Order, Battle Bond, Flash Fire after
  a Mega Evolution. None is in the 1,248 screenshots: the log panel was rarely opened in manual play.
- Found: the game writes Slow Start as "The opposing Regigigas is slow to get going!" with the banner
  "Regigigas's Slow Start" (Showdown: "can't get it going"), seen as a battle message in a double battle.
- Commander is doubles only; not needed for singles.

## The move to Champions Gym 0.9.0.dev0 (plan, written before it)

The table below is the plan written before the move: its "Before" column is what pcsa had then, not today. The
pin and the docs have moved since. The network rows were left for the neural player, which has since been removed
with everything only it used: `assets/game/cg/vocab.json`, `tools/data/cg_vocab.py`, the `network` files named
below (other than the scorer), `docs/neural-player.md` and the dashboard's network matrix.

The M-D wheel speaks MODEL contract 0.7, not 0.6. Contract 0.7 changes the whole observation and action layout
(6 rows of 312, one 14-wide action space for both sides, team preview no longer the model's), so no 0.6
checkpoint can be extended into it; a new network must be trained (CG's MODEL.md: nothing has been trained on
0.7). The neural player was not moved and has been removed: `config/agent.yaml` plays with CG's built-in `lookahead`
(`tower` at first), with pcsa-modeling's 0.7 network as its scorer since 0.9.0.dev4. The pin has since moved
to 0.9.0.dev4 (LIVE contract 0.10, scorer contract 0.3), set by hand in `pyproject.toml`, `uv.lock` and
`tools.lock.json` to the wheel of the GitHub release v0.9.0.dev4.

| Where | Before the move | With 0.9.0.dev0 |
|---|---|---|
| `pyproject.toml`, `uv.lock`, `tools.lock.json` | 0.7.1 wheel, URL, sha256 | 0.9.0.dev0 wheel (no release yet) |
| `tools.lock.json` `showdown` | c0845f33d | 8a85dddf9 or later; then regenerate `assets/game/cg/*` from CG's export |
| `assets/game/cg/vocab.json` | 393 / 516 / 168 / 319 | `tools/data/cg_vocab.py --source <CG>` after installing the wheel (append-only, checked); mega_stones 81 → 85 |
| `network/layout.py` | CONTRACT 0.6, VOCAB, 11 / 13 actions, 12 rows, preview constants, F8-10 | 0.7: 14 actions, 6 rows, vocab 425 / 180 / 320 / 526, no preview |
| `network/cg_adapter.py` | checks `PREVIEW0`, `preview_picks` | gone in 0.7: check `N_ACTIONS` 14, `N_TURN_ACTIONS` 11; add `opp_preview` inputs |
| `network/model.py`, `checkpoint.py`, `policy.py` | 0.6 network, `action_mask`, scores of 71 | a 0.7 network; the policy's shapes as CG's `SHAPES` |
| `network/rules.py:84`, `:125-129` | 0.6 volatile bits, three removed feature names | magnetrise 20, smackdown 21; 0.7 names |
| `network/search.py`, `searching.py`, `choosing.py`, `preview_search.py`, `live_rules.py` | 11 x 13, `masks().reshape(2, 11)`, preview picks | 14 wide; preview by a picker |
| `cg/serve.py` | overrides `Session._ask(seq, kind)` | unchanged in reg-md (checked); preview answers come from the fallback player |
| `run/watch_matrix.py`, `run/static/matrix.js` | 11 x 13 folded to 11 x 9 | out of scope while the dashboard is off |
| tests pinning the above | `tests/network/*`, `tests/cg/test_neural_cg.py`, `tests/unit/test_tools.py` | follow the layout |
| `ARCHITECTURE.md`, `docs/neural-player.md`, `NOTICE.md` | 0.4.0 / 0.6 | 0.9.0.dev0 / 0.7 |

Requests to Champions Gym from playing on 0.9.0.dev0 (mid-turn messages, critical hits): [cg-requests.md](cg-requests.md).

Unchanged by the wheel: `cg/startup.py`, `common/setup.py` (they read the contract versions by name),
`events/live_ids.VERSION` (0.10 since the move to 0.9.0.dev3; 0.9.0.dev4 only adds fields to `notes.search`).

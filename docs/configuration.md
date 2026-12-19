# Configuration

Generated from `config/agent.yaml` by `tools/config_reference.py`; edit the YAML file, not this page.

Every value below is the shipped one. `--set section.key=value` on any `pcsa` command, or the environment
variable `PCSA__section__key`, changes one for a single run. Unknown and missing keys are refused at start-up.


## `screen_config`

`screen.yaml`: screen layout and regions, relative to this folder


## `decide`

who picks the action

| Key | Value | Meaning |
|---|---|---|
| `decide.player` | `cg` | cg: Champions Gym (the cg section); first: the first legal action (tests only) |

## `cg`

Champions Gym and the player it runs (pcsa.cg)


### Connection

| Key | Value | Meaning |
|---|---|---|
| `cg.transport` | `subprocess` | subprocess: JSON lines on stdin and stdout; inprocess: a Python entry point |
| `cg.command` | `['{python}', -m, pcsa.cg.serve]` | subprocess: {python} is this environment's interpreter |
| `cg.entry` | `null` | inprocess: "package.module:name", a handle(message) callable or a class with .handle |
| `cg.args` | `{}` | inprocess: keyword arguments for the entry class |
| `cg.python_path` | `[]` | directories first on sys.path (inprocess) or the child's PYTHONPATH; relative: repo root |
| `cg.env` | `{}` | subprocess: extra environment variables |
| `cg.run_log_dir` | `cg` | CG's log folder inside the run folder; null: none |

### Player

CG's lookahead search, with pcsa's network scoring its positions.

| Key | Value | Meaning |
|---|---|---|
| `cg.player` | `lookahead@depth=3,worlds=16,blend=0.65,innerblend=0.3,rewardmix=0.05,rootkeep=5,rules=1,maxsame=4,maxswitches=2,keepswitches=0,onemega=1,unseen=1,budget_ms=16000,threads=8,memory_mb=16000,previewdraws=2,previewplayouts=1,previewms=45000` | Search: depth = turns searched (one scorer call per turn; deeper turns are pruned by the network's odds for both sides). worlds = guesses of the opponent's three and their builds. blend = weight of the replies' odds-weighted mean against the worst reply, at the root; innerblend = the same below the root. blend 0.65 with innerblend 0.3: 18 Dec 2026, over 2,967 recorded turns of 678 battles the root re-scored at 0.65 chose actions worth +0.004 more (95% +0.002 to +0.006) against the reply the opponent really made, judged on worlds the choice was not made on; 0.3 below the root is what those turns were searched with. rewardmix = share of a line's value from CG's reward (HP, and above all faints: theirs +, ours -). rootkeep = root actions searched deeper, so a strong move cut on the one-turn look is still searched. budget_ms = time per decision, kept under cg.timeout_s; CG predicts the scorer's time and prunes or drops a level that would not fit. budget_ms 16000 (18 Dec 2026): at 9000 the third turn was dropped on 35% of turns (76 of 215), which then finished in about 1.2 s; 97% of turn requests have 22 s or more to answer in. 16 dropped turns replayed: at 16000 the third turn completed on 14 (8 to 16 s) and the decision changed on 4 of them (6 of 16 without a limit). Rules: rules=1 turns on CG's rule masks. maxsame and maxswitches cap repeating a move and chains of switches. onemega=1 brings exactly one Mega stone when a three with one exists; each move is searched with and without Mega Evolution. unseen=1 lets the opponent switch to members not yet sent out. Team preview: previewdraws, previewplayouts and previewms set how our three are chosen. Options not set here: the evidence checks (choice_lock, entry, leftovers, life_orb, rocky_helmet, speed, speedfix) are on by default (checks=0 turns them off); lead=<species id> leads with that Pokémon when brought. Opponent builds come from CG's pool: teams pcsa has met (with reviewed build alternatives), public teams and CG's own pool. New sightings reach play through a CG release (the builds sweep, .claude/skills/builds-sweep). Without torch: "lookahead@depth=4,worlds=2,rules=1,onemega=1", with only brings in player_args. avoid_leads: 16 Dec 2026, leading Salamence won 44% of 126 battles against 56% for the other leads. gallade (18 Dec 2026): at 1880 and above, leading Gallade won 32% of 22 battles where the preview search expected 68%, against 48% of 176 for Archaludon, Basculegion, Golisopod and Primarina leads; brought behind it won 46% of 13. |
| `cg.avoid_leads` | `[salamence, gallade]` | avoid_together: 17 Dec 2026, over 348 battles of this team Primarina with Salamence won 46% of 122 against 59% for the other trios, on every day and in every rating band, where the preview search expected 3 points less; the next trio costs 0.04 of search value on average. Gallade with Golisopod won 38% of 21. |
| `cg.avoid_together` | `[[primarina, salamence], [gallade, golisopod]]` | standoff_turns, standoff_lead: once our active has stayed in this many turns in a row, a switch or pivot CG scores within standoff_lead of its choice is played. 18 Dec 2026, 1,363 battles: in such spots attacking again won 35% of 109 battles (the search expected 43%) and the switch was expected to win 41%. null: off. |
| `cg.standoff_turns` | `5` |  |
| `cg.standoff_lead` | `0.2` |  |
| `cg.standoff_min_hp` | `0.25` | 18 Dec 2026: an active under a quarter of its HP stays in (a healthy teammate would take the hit to save little) standoff_drowsy_lead: an active that Yawn puts to sleep this turn leaves when a switch or pivot scores this close. 18 Dec 2026: staying in drowsy won 27% of 37 battles against 59% expected; switching out won 41% of 32 against 52%. |
| `cg.standoff_drowsy_lead` | `0.25` | lead_odds: our three are the ones with the best average value against the leads they really use, in place of CG's pick (average + worst case, then playouts). null: CG's pick. |
| `cg.lead_odds` | `assets/sets/opp_leads.json` | read_top_p: reading them: an action's worst case counts only their likeliest replies, up to this share of the odds (lower: harder reads). null: every reply, as CG scores it. off 17 Dec 2026: read_top_p: 0.5 |
| `cg.player_args` |  | lookahead's files (tools/lookahead_files.py) and its scorer; relative: the repo root |
| `cg.player_args.brings` | `assets/sets/lookahead_brings.json` | the opponent's bring rates at team preview |
| `cg.player_args.scorer` | `pcsa.network.scorer:Scorer` |  |
| `cg.player_args.scorer_args` | `{checkpoint: assets/models/clone-1218-iter-00100.pt, device: cpu, threads: 12, history: 15}` | threads 12 (18 Dec 2026): one heavy turn (65,600 positions, three deep) took 14.1 s of scorer time with 6 threads and 10.0 s with 12 (16 was no faster), the same answer; with the 16 s budget this keeps more third turns inside it. checkpoint: live-all-3ep after 100 iterations against the clone of real opponents (65% vs the clone). device: cuda or cpu. threads: CPU threads for torch. history: earlier requests CG sends with each world (at most 15). |

### Time limits

| Key | Value | Meaning |
|---|---|---|
| `cg.timeout_s` | `30.0` | per call: budget_ms plus the scorer call under way, which CG never cuts; never past the decision's deadline less the tap reserve |
| `cg.preview_timeout_s` | `50.0` | the team preview call: previewms plus a margin, still capped by the selection timer. If it runs out, the first three in box order are brought |
| `cg.margin_s` | `0.5` | the answer must be back this long before the runner stops waiting |
| `cg.start_timeout_s` | `60.0` | CG is started and its status checked before the first battle |

### Battle messages

| Key | Value | Meaning |
|---|---|---|
| `cg.mid_turn_events` | `true` | on: messages read before a replacement (live/midturn.py) go to CG ahead of the request, which is answered from a provisional copy of the battle; the turn's log rows follow. Off: the replacement is decided without them. Known gaps: CG's SCORER.md section 11 |

## `device`

the phone over ADB, and how frames are captured

| Key | Value | Meaning |
|---|---|---|
| `device.serial` | `null` | null: the single authorized device |
| `device.timeout_s` | `15` | per ADB call |
| `device.stay_awake` | `true` | keep the screen on over USB during runs; the previous setting is restored on exit |
| `device.capture` | `scrcpy` | scrcpy: scrcpy's video stream (milliseconds); screencap: adb screencap (0.6-2 s) |
| `device.stream_fps` | `15` | scrcpy: frames a second at most (the phone sends one only when the screen changes) |
| `device.retry` |  | failed ADB calls |
| `device.retry.attempts` | `4` | per call before the session is restarted |
| `device.retry.base_s` | `0.5` | exponential backoff: base, 2*base, 4*base ... up to max_s |
| `device.retry.max_s` | `8.0` |  |
| `device.retry.reconnect_wait_s` | `20` | adb wait-for-device limit after a reconnect |

## `run`

how long a run lasts and how it recovers

| Key | Value | Meaning |
|---|---|---|
| `run.name` | `run` | run folder prefix under output/runs |
| `run.seed` | `null` | null: a new random seed; a number repeats choices and taps |
| `run.battles` | `100` | battles with a decided outcome before the run finishes |
| `run.max_battles_total` | `120` | limit on battles started, opponent forfeits included |
| `run.stop_rating` | `2050` | the run ends at the lobby once a rating read reaches this; null: off |
| `run.count_forfeits` | `false` | whether opponent forfeits count towards battles |
| `run.max_restarts_per_hour` | `20` |  |
| `run.restart_backoff_s` | `[5.0, 15.0, 30.0, 60.0]` | wait before the nth restart within the hour; the last repeats |
| `run.rank_carry_s` | `300.0` | the previous run's last rank read is reused when it is this recent; any older and a battle could have been played in between |

## `timing`

waits, settles and deadlines (seconds)


### Taps and settles

| Key | Value | Meaning |
|---|---|---|
| `timing.inter_tap_s` | `0.5` | between taps of one plan |
| `timing.post_action_wait_s` | `10.0` | after an action's last tap, before the next screen check |
| `timing.fight_settle_s` | `0.9` | after Fight, before the move list is read |
| `timing.back_settle_s` | `0.7` | after Back |
| `timing.party_settle_s` | `0.9` | a switch: after Pokémon and after Switch In, before the party screen is read |
| `timing.team_menu_settle_s` | `0.8` | before each capture of a team page |
| `timing.log_open_settle_s` | `1.2` | after opening the battle log |
| `timing.log_swipe_settle_s` | `0.6` | after a log swipe |
| `timing.lobby_settle_s` | `2.0` | after a lobby poll (and its Begin Matchmaking tap) |
| `timing.transient_wait_s` | `3.0` | the phone did not answer: wait before observing again |
| `timing.team_done_wait_s` | `1.5` | after the lineup's Done: an immediate frame can still show team selection, and a second Done would land on the prep screen's Standing By |
| `timing.refusal_read_s` | `0.6` | after a replacement's taps, before looking for a refusal message |
| `timing.reread_s` | `1.0` | between two readings of a surface that is neither the action screen nor one Back leaves |

### Screen checks

| Key | Value | Meaning |
|---|---|---|
| `timing.poll_interval_s` | `1.0` | the longest pause after a screen check |
| `timing.poll_cycle_s` | `2.0` | a screen check starts this long after the previous one; a slower check is followed at once |

### Move list

| Key | Value | Meaning |
|---|---|---|
| `timing.move_peek` | `when_needed` | always: look at the move list before every action turn (Fight, read, Back). when_needed: skip the look (about 3.4 s a turn) and take move names from the team sheet, PP from the log count and the Mega button from the log; the move row is then tapped twice. A turn still looks when a move's counted PP is 4 or less, the log read lost or doubted rows, the last taps did not go through, last turn's Mega is not in the log, or the battle was joined midway or could not be tracked |
| `timing.move_look_s` | `6.0` | one look at the move screen: Fight, the list read, Back |
| `timing.move_looks` | `2` | the look, and one more after backing out of another surface |

### Turn and lineup deadlines

| Key | Value | Meaning |
|---|---|---|
| `timing.max_turn_s` | `40.0` | from the first action-screen capture to the last tap |
| `timing.blind_last_s` | `2.0` | this close to the taps' deadline they are not checked (the game decides at 0) |
| `timing.forced_retry_s` | `40.0` | a replacement is answered until this long after its screen was first seen |
| `timing.team_budget_s` | `45.0` | lineup deadline when the selection timer cannot be read |
| `timing.roster_wait_until_s` | `60` | selection seconds left below which a lineup is chosen without the opponent's names |
| `timing.team_capture_attempts` | `7` | captures per team page before the read gives up |
| `timing.team_read_budget_s` | `90.0` | back to the lobby after the team sheet is read |

### Stuck detection

| Key | Value | Meaning |
|---|---|---|
| `timing.no_progress_s` | `420` | no tap and no screen change for this long: the session restarts |
| `timing.default_screen_timeout_s` | `60` | time on one screen before the session restarts, unless listed below |
| `timing.screen_timeouts` |  | per screen: time on it before the session restarts |
| `timing.screen_timeouts.matchmaking` | `240` |  |
| `timing.screen_timeouts.prep` | `240` |  |
| `timing.screen_timeouts.transition` | `150` |  |
| `timing.screen_timeouts.wait` | `150` |  |
| `timing.screen_timeouts.rewards` | `90` |  |
| `timing.screen_timeouts.result` | `90` |  |
| `timing.screen_timeouts.forfeit_msg` | `90` |  |
| `timing.screen_timeouts.unknown` | `45` |  |
| `timing.screen_timeouts.lobby` | `60` |  |
| `timing.screen_timeouts.options` | `60` |  |
| `timing.screen_timeouts.team_select` | `100` |  |
| `timing.screen_timeouts.action` | `120` |  |
| `timing.screen_timeouts.forced` | `90` |  |
| `timing.screen_timeouts.party` | `30` |  |
| `timing.screen_timeouts.moves` | `30` |  |
| `timing.screen_timeouts.log` | `30` |  |
| `timing.screen_timeouts.switch_popup` | `30` |  |
| `timing.screen_timeouts.rank_up` | `120` |  |
| `timing.screen_timeouts.rating_dialog` | `30` |  |
| `timing.screen_timeouts.dialog` | `30` |  |
| `timing.screen_timeouts.comm_error` | `30` |  |
| `timing.screen_timeouts.title` | `60` |  |
| `timing.screen_timeouts.home` | `60` |  |
| `timing.screen_timeouts.battle_modes` | `60` |  |
| `timing.screen_timeouts.ranked_formats` | `60` |  |

## `log`

reading the in-game battle log after each turn

| Key | Value | Meaning |
|---|---|---|
| `log.captures_max` | `24` | captures per turn; scrcpy captures are free, so seconds_max is the real limit |
| `log.seconds_max` | `18.0` | stop scrolling after this and act on what was read; the move deadline still applies |
| `log.drag` |  | drags toward older entries; start and end are drawn at random inside these ranges |
| `log.drag.x` | `[0.513, 0.684]` |  |
| `log.drag.y_start` | `[0.231, 0.278]` |  |
| `log.drag.y_end` | `[0.833, 0.870]` |  |
| `log.drag.steps` | `8` |  |
| `log.drag.hold_s` | `0.35` |  |
| `log.paging` |  | the heading skipped turns with no action screen of ours: page back with the arrows |
| `log.paging.enabled` | `true` |  |
| `log.paging.settle_s` | `0.8` | after an arrow tap, before the heading is read |
| `log.paging.step_s` | `1.6` | planning: one arrow tap and its heading check |
| `log.paging.page_min_s` | `4.0` | planning: one missed page (and the least time left to start one) |
| `log.paging.seconds_max` | `10.0` | budget per missed page |
| `log.close_taps` | `3` | Back taps while a fresh frame still shows the panel (one tap does not always close it) |
| `log.close_recheck_s` | `0.3` | a second frame before tapping again: one frame may lag the close |
| `log.overlay_waits` | `4` | captures a settling view may wait for a timer box to go |
| `log.notice_waits` | `10` | the same for an Android notification, which stays about 5 s |

## `taps`

taps needed to submit a choice

| Key | Value | Meaning |
|---|---|---|
| `taps.focused_move_taps` | `1` | a focused move row submits on the next tap |
| `taps.unfocused_move_taps` | `2` | the first tap focuses, the second submits |
| `taps.focused_party_taps` | `1` |  |
| `taps.unfocused_party_taps` | `2` |  |

## `navigator`

moving between screens outside a battle, and riding out disconnects


### Unknown screens and stuck edges

| Key | Value | Meaning |
|---|---|---|
| `navigator.unknown_wait_s` | `5.0` | wait between rounds on an unknown screen |
| `navigator.unknown_max_rounds` | `6` | rounds before navigation gives up and recovers |
| `navigator.edge_settle_s` | `1.5` | after a navigation tap |
| `navigator.max_taps_per_edge` | `3` | taps on one screen without it changing before navigation gives up and recovers |

### Disconnects

Mid-battle, an unknown screen, a communication error, a dialog or a long loading frame is ridden out by tapping the screen centre (or an OCR-confirmed OK, Close, Continue, Cancel or Not now) once per round until a battle, post-battle or lobby screen returns

| Key | Value | Meaning |
|---|---|---|
| `navigator.disconnect_max_taps` | `40` | rounds before the session restarts |
| `navigator.disconnect_max_s` | `180.0` | time for the whole ride-out before the session restarts |
| `navigator.disconnect_settle_s` | `3.0` | wait after each round |
| `navigator.disconnect_blank_s` | `45.0` | a loading frame mid-battle counts as a disconnect after this long |
| `navigator.unknown_grace_s` | `8.0` | an unknown screen mid-battle counts as a disconnect after this long (an animation can read as nothing for a frame or two) |

### Limits

| Key | Value | Meaning |
|---|---|---|
| `navigator.nav_seconds` | `180.0` | `pcsa nav` without --seconds |
| `navigator.max_begin_taps` | `2` | Begin Matchmaking taps between two battles |
| `navigator.max_continue_taps` | `3` | Continue Battling taps before going to the lobby instead |
| `navigator.max_team_repairs` | `2` | lineups finished from the markers before the session pauses |
| `navigator.max_rating_waits` | `3` | rewards-screen polls that wait for the rating to change |

## `degrade`

time held back so a late decision still gets its taps in

| Key | Value | Meaning |
|---|---|---|
| `degrade.tap_reserve_s` | `2.5` | the decision must finish this long before the turn's deadline |
| `degrade.decide_reserve_s` | `3.0` | time kept for the decision: no move-list look starts inside tap_reserve_s plus this |
| `degrade.peek_attempts` | `2` | tries at reading the move list |

## `ocr`

text reading (PP-OCRv5 ONNX models)

| Key | Value | Meaning |
|---|---|---|
| `ocr.det_model` | `ch_PP-OCRv5_det_mobile.onnx` |  |
| `ocr.rec_model` | `en_PP-OCRv5_rec_mobile.onnx` |  |
| `ocr.det_limit_side_len` | `736` |  |
| `ocr.det_limit_type` | `min` | min: the short side is scaled up to at least the limit; max: the long side is shrunk to it |
| `ocr.threads` | `6` | a frame takes about 1.8 s with 8 threads; 6 leaves headroom (8 crashed the laptop with the scorer on the GPU) |
| `ocr.min_confidence` | `0.80` | text read with lower confidence is ignored |

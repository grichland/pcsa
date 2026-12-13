# Configuration

Generated from `config/agent.yaml` by `tools/config_reference.py`; edit the YAML file, not this page.

Every value below is the shipped one. `--set section.key=value` on any `pcsa` command, or the environment
variable `PCSA__section__key`, changes one for a single run. Unknown and missing keys are refused at start-up.


## `screen_config`

`screen.yaml`


## `decide`


| Key | Value | Meaning |
|---|---|---|
| `decide.player` | `cg` | cg: Champions Gym (the section below); first: the first legal action (for tests) |

## `cg`

Champions Gym and the player it runs (pcsa.cg)

| Key | Value | Meaning |
|---|---|---|
| `cg.transport` | `subprocess` | subprocess: JSON lines on stdin and stdout; inprocess: a Python entry point |
| `cg.command` | `['{python}', -m, pcsa.cg.serve]` | subprocess: {python} is this environment's interpreter |
| `cg.entry` | `null` | inprocess: "package.module:name", a handle(message) callable or a class with .handle |
| `cg.args` | `{}` | inprocess: keyword arguments for the entry class |
| `cg.player` | `lookahead@depth=3,worlds=16,blend=0.3,rewardmix=0.05,rootkeep=5,rules=1,maxsame=4,maxswitches=2,keepswitches=0,onemega=1,unseen=1,budget_ms=15000,threads=8,memory_mb=16000,previewdraws=2,previewplayouts=1,previewms=45000` | CG's built-in search with pcsa's network as its scorer (pcsa.network.scorer). depth=3: three turns searched, the positions scored by the network (one scorer call per turn; the deeper turns pruned by the network's odds of both sides). worlds=16: sixteen guesses of their three and builds. blend=0.2: the reply odds' mean against the worst reply. rewardmix=0.05: 5% of a line's value from the built-in damage reward. rootkeep=5: five root actions searched deeper instead of three, so a strong move cut on the one-turn look still gets searched. budget_ms=15000 (owner, 13 Dec 2026; was 9000, when 27% of turns dropped the third turn for time with a median 1.2 s spent, and turns took 12.7 s median, 24.2 s at p99, of max_turn_s 40): under cg.timeout_s; CG predicts the scorer's time and prunes or drops a level that would not fit. rules=1: CG's port of the rule masks (limits 3, mirrors=primarina). maxsame=4, maxswitches=2: at 3 the same move was barred right after it had KOd, and long switch chains let a setup sweeper set up. onemega=1: our three hold exactly one Mega stone, when such a three exists; megaonly stays 0, so each move is searched plain and with Mega Evolution. unseen=1: in each world the opponent may switch to members not yet sent out (CG's default 0 allows only those that have entered). The evidence checks (choice_lock, entry, leftovers, life_orb, rocky_helmet, speed, speedfix) are on by default; ",checks=0" turns them off. Append ",lead=<species id>" to lead with it when it is brought. history: 15, CG sends each world's 15 earlier requests. Their builds come from Champions Gym's own pool: the teams pcsa met with their reviewed build alternatives (a brought sighting counts 5 times, seenweight), op.gg teams at weight 3 and CG's original pool at 1. A new sighting reaches play through a CG release: run the builds sweep (.claude/skills/builds-sweep) and hand CG its export. The way back, CG's own reward without torch: "lookahead@depth=4,worlds=2,rules=1,onemega=1" with only brings in player_args. |
| `cg.player_args` |  | lookahead's files (tools/lookahead_files.py) and its scorer; relative: the repo root |
| `cg.player_args.brings` | `assets/sets/lookahead_brings.json` | their bring rates at preview |
| `cg.player_args.scorer` | `pcsa.network.scorer:Scorer` | checkpoint (the owner, 11 Dec 2026): the base network's opponent head tuned for 3 epochs (lr 5e-3) on all 4,535 live rows, the last epoch kept: top-1 50.6%, top-3 85.1% on them (the base 49.5%, 84.7%). Tuned on the 3,637 older rows with 130 later battles held out, epoch 3 named 50.3% of the held-out rows (top-3 83.9%) and the base 49.4% (82.5%); the 9 Dec network (-live-03363) 37.9% (73.3%), having memorised its rows. |
| `cg.player_args.scorer_args` | `{checkpoint: assets/models/ladder-trained-00600-live-all-3ep.pt, device: cpu, threads: 6, history: 15}` |  |
| `cg.python_path` | `[]` | directories first on sys.path (inprocess) or in the child's PYTHONPATH; relative: repo root |
| `cg.env` | `{}` | subprocess: extra environment variables |
| `cg.run_log_dir` | `cg` | CG's log folder inside the run folder; null: none |
| `cg.timeout_s` | `18.0` | per call, and never past the decision's deadline less the tap reserve: the 15 s budget_ms plus the scorer call under way, which CG never cuts |
| `cg.preview_timeout_s` | `50.0` | the team preview call: previewplayouts plays out our threes for previewms (45 s) plus a margin; the selection timer's deadline still caps it. At 30 most previews got no answer and the first three in box order were brought |
| `cg.margin_s` | `0.5` | our answer must be back this long before the runner stops waiting |
| `cg.start_timeout_s` | `60.0` | CG is made and its status checked before the first battle |
| `cg.mid_turn_events` | `true` | on: the battle messages read before a replacement (live/midturn.py) go to Champions Gym as a screen_messages message ahead of the request; it answers from a provisional copy, and the turn's log rows follow in their own order. Off: the replacement is decided without them. With the scorer the replace request's root is built from that provisional copy, and in the live order its leaves never get the turn's unread rows (Champions Gym's SCORER.md section 11, known gaps 1 and 2) |

## `device`


| Key | Value | Meaning |
|---|---|---|
| `device.serial` | `null` | null: the single authorized device |
| `device.timeout_s` | `15` |  |
| `device.stay_awake` | `true` | svc power stayon usb during runs; previous value restored on exit |
| `device.capture` | `scrcpy` | scrcpy: frames from scrcpy's video stream (milliseconds); screencap: adb screencap (0.6-2 s) |
| `device.stream_fps` | `15` | scrcpy: frames a second at most (the phone sends one only when the screen changes) |
| `device.retry` |  |  |
| `device.retry.attempts` | `4` | per ADB call before the session is restarted |
| `device.retry.base_s` | `0.5` | exponential backoff: base, 2*base, 4*base ... up to max_s |
| `device.retry.max_s` | `8.0` |  |
| `device.retry.reconnect_wait_s` | `20` | adb wait-for-device bound after a reconnect |

## `run`


| Key | Value | Meaning |
|---|---|---|
| `run.name` | `run` | run folder prefix under output/runs |
| `run.seed` | `null` | null: a new random seed; a number repeats choices and taps |
| `run.battles` | `100` | battles with a decided outcome before the run finishes |
| `run.max_battles_total` | `120` | bound on battles started, including opponent forfeits |
| `run.stop_rating` | `2050` | the run ends at the lobby once a rating read reaches this (owner, 9 Dec 2026); null: off |
| `run.count_forfeits` | `false` |  |
| `run.max_restarts_per_hour` | `20` |  |
| `run.restart_backoff_s` | `[5.0, 15.0, 30.0, 60.0]` | wait before the nth restart within the hour; the last repeats |
| `run.rank_carry_s` | `300.0` | the previous run's last rank read is carried over when it is this recent; longer and a battle could have been played in between |

## `timing`


| Key | Value | Meaning |
|---|---|---|
| `timing.inter_tap_s` | `0.5` |  |
| `timing.post_action_wait_s` | `10.0` |  |
| `timing.poll_interval_s` | `1.0` | the longest pause after a screen check |
| `timing.poll_cycle_s` | `2.0` | a screen check starts this long after the one before; a slower check is followed at once |
| `timing.fight_settle_s` | `0.9` |  |
| `timing.back_settle_s` | `0.7` |  |
| `timing.party_settle_s` | `0.9` | a switch: after Pokemon and after Switch In, before the party screen is read |
| `timing.move_peek` | `when_needed` | always: look at the move list before every action turn (Fight, read, Back). when_needed: skip the look (about 3.4 s a turn) and take move names from the team sheet, PP from the log count and the Mega button from the log; the move row is then tapped twice. The turn still looks when a move's counted PP is 4 or less, the log read lost or doubted rows, the last taps did not go through, a Mega chosen last turn is not in the log, the battle was picked up midway or could not be tracked. |
| `timing.team_menu_settle_s` | `0.8` |  |
| `timing.team_done_wait_s` | `1.5` | after the lineup's Done, before the next screen check: a frame taken at once still shows team selection (moto g play, runs 20261204-151740 to -164939), and a second Done would land on the prep screen's Standing By |
| `timing.log_open_settle_s` | `1.2` |  |
| `timing.log_swipe_settle_s` | `0.6` |  |
| `timing.max_turn_s` | `40.0` | from the first action-screen capture to the last tap |
| `timing.team_budget_s` | `45.0` | lineup deadline when the selection timer cannot be read |
| `timing.no_progress_s` | `420` | no tap and no screen change for this long -> session restart |
| `timing.default_screen_timeout_s` | `60` |  |
| `timing.screen_timeouts` |  | seconds on one screen before the session restarts |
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
| `timing.lobby_settle_s` | `2.0` | after a lobby poll (and its Begin Matchmaking tap) |
| `timing.transient_wait_s` | `3.0` | the phone did not answer: wait before observing again |
| `timing.move_look_s` | `6.0` | a look at the move screen: Fight, the list read, Back |
| `timing.move_looks` | `2` | the look, and one more after backing out of another surface |
| `timing.reread_s` | `1.0` | before the taps: between two readings of a surface that is neither the action screen nor one Back leaves |
| `timing.blind_last_s` | `2.0` | this close to the taps' deadline they go unseen (the game's choice at 0 is not ours) |
| `timing.forced_retry_s` | `40.0` | a replacement is answered until this long after its screen was first seen |
| `timing.refusal_read_s` | `0.6` | after a replacement's taps, before the refusal is looked for: the message holds still for a frame first |
| `timing.team_capture_attempts` | `7` | captures per team page before the read gives up (4 gave up on a details page) |
| `timing.team_read_budget_s` | `90.0` | back to the lobby after the team sheet is read |
| `timing.roster_wait_until_s` | `60` | selection seconds left below which a lineup is chosen even without our names |

## `log`

in-game battle log collection, per turn

| Key | Value | Meaning |
|---|---|---|
| `log.captures_max` | `24` | with scrcpy a capture is free; seconds_max bounds the time (18-row pages needed more than 10) |
| `log.seconds_max` | `18.0` | stop scrolling after this; act on what was read. 12 s ran out 3 rows short of a turn with a Mega and a 5-hit move (run 20261203-140100-tower); the move time still bounds it |
| `log.drag` |  | drag toward older entries; start and end drawn at random inside these ranges |
| `log.drag.x` | `[0.513, 0.684]` |  |
| `log.drag.y_start` | `[0.231, 0.278]` |  |
| `log.drag.y_end` | `[0.833, 0.870]` |  |
| `log.drag.steps` | `8` |  |
| `log.drag.hold_s` | `0.35` |  |
| `log.paging` |  | heading jumped past turns with no action screen of ours: page back with the arrows |
| `log.paging.enabled` | `true` |  |
| `log.paging.settle_s` | `0.8` | after an arrow tap, before the heading is read |
| `log.paging.step_s` | `1.6` | planning: one arrow tap and its heading check |
| `log.paging.page_min_s` | `4.0` | planning: one missed page (and the least time left to start one) |
| `log.paging.seconds_max` | `10.0` | climb budget per missed page |
| `log.close_taps` | `3` | Back taps while a fresh frame still shows the panel (about 1 in 4 did not close it on one phone) |
| `log.close_recheck_s` | `0.3` | a second frame before tapping again: one frame may lag the close |
| `log.overlay_waits` | `4` | captures a settling view may wait for a timer box to go |
| `log.notice_waits` | `10` | the same for an Android notification, which stays about 5 s |

## `taps`


| Key | Value | Meaning |
|---|---|---|
| `taps.focused_move_taps` | `1` | a focused move row submits on the next tap |
| `taps.unfocused_move_taps` | `2` | first tap focuses, second submits |
| `taps.focused_party_taps` | `1` |  |
| `taps.unfocused_party_taps` | `2` |  |

## `navigator`


| Key | Value | Meaning |
|---|---|---|
| `navigator.unknown_wait_s` | `5.0` |  |
| `navigator.unknown_max_rounds` | `6` |  |
| `navigator.edge_settle_s` | `1.5` |  |
| `navigator.max_taps_per_edge` | `3` | Disconnect during a battle: while a battle is in progress and the phone shows an unknown screen, a communication error, a dialog or a long blank/loading frame, tap the screen centre (or an OCR-confirmed OK / Close / Continue / Cancel / Not now) once per round until a battle, post-battle or lobby screen returns. |
| `navigator.disconnect_max_taps` | `40` | rounds (taps, or skipped taps when forbidden text is under the centre) before restart |
| `navigator.disconnect_max_s` | `180.0` | seconds of the whole ride-out before the session restarts |
| `navigator.disconnect_settle_s` | `3.0` | wait after each round before observing again |
| `navigator.disconnect_blank_s` | `45.0` | a transition (black/loading) frame mid-battle counts as a disconnect after this long |
| `navigator.unknown_grace_s` | `8.0` | an unknown screen mid-battle counts as a disconnect after this long (an animation's banner can read as nothing for a frame or two) |
| `navigator.nav_seconds` | `180.0` | `pcsa nav` without --seconds |
| `navigator.max_begin_taps` | `2` | Begin Matchmaking taps between two battles |
| `navigator.max_continue_taps` | `3` | Continue Battling taps before going to the lobby instead |
| `navigator.max_team_repairs` | `2` | lineups finished from the markers before the session pauses |
| `navigator.max_rating_waits` | `3` | rewards-screen polls that wait for the rating to change |

## `degrade`


| Key | Value | Meaning |
|---|---|---|
| `degrade.tap_reserve_s` | `2.5` |  |
| `degrade.decide_reserve_s` | `3.0` |  |
| `degrade.peek_attempts` | `2` |  |

## `ocr`


| Key | Value | Meaning |
|---|---|---|
| `ocr.det_model` | `ch_PP-OCRv5_det_mobile.onnx` |  |
| `ocr.rec_model` | `en_PP-OCRv5_rec_mobile.onnx` |  |
| `ocr.det_limit_side_len` | `736` |  |
| `ocr.det_limit_type` | `min` | max: the long side is shrunk to the limit |
| `ocr.threads` | `6` | a whole frame is read in about 1.8 s (8 threads); 6 since 4 Dec 2026: the laptop crashed with the scorer on the GPU |
| `ocr.min_confidence` | `0.80` |  |

# Architecture

## What runs where

```
phone screen --adb--> phone/ --rows--> battle/ + events/ --LIVE events--> cg/ --JSON lines--> pcsa.cg.serve (own process)
                                                                                               Champions Gym Session
     taps <--adb-- live/ <--order-- decide/ <------------- order, Battle, network outputs ---  + pcsa.network.policy
```

The controller process reads the phone and taps. It holds no battle state of its own beyond the rows it has
read: Champions Gym (CG) builds the Battle from the events, decides what is legal, and asks the player. The
player process is this repo's `pcsa.cg.serve`, a thin wrapper around CG's `Session` that runs CG's neural
player shell with the policy in `pcsa.network`; it is the only process that loads torch.

## Packages

| Package | Question it answers |
|---|---|
| `common` | paths, config schema, clock, logging, errors, shared types; setup and doctor |
| `battle` | game knowledge with no phone and no engine: ids, names, stats, the team text, parsing a log row, hints for the request (PP counted, Choice lock, Encore, Taunt) |
| `phone` | reading the device: adb screenshots, screens, OCR, sprites, the log panel, team sheets, calibration |
| `events` | log rows to Champions Gym's LIVE events, and the whole-battle stream from recordings |
| `decide` | the one interface to whatever decides: Request, Offer, Order, Player; the runner that asks the Player on a worker thread and falls back so there is always an order |
| `cg` | the Champions Gym Player: messages, transport (a subprocess speaking JSON lines, or in process), start-up check, the resend after a restart; `serve.py` and `view.py` run inside the player process |
| `network` | the neural player's network, inference only, copied from the training code (each file names its source), and the policy CG's shell runs; `network/scorer/`, pcsa-modeling's network as the scorer of CG's `lookahead` |
| `live` | live play on the phone: device input, taps, navigation, session, turn pipeline, handlers, supervisor |
| `run` | run records and their read-only view: battle bookkeeping, the recorder, the `pcsa watch` dashboard |
| `sprite_training` | the sprite network's trainer, `pcsa train sprites` |
| `cli` | the `pcsa` command; each command imports its code only when it runs |

Rules enforced by `import-linter` (`.importlinter`) in CI:

- torch is imported only by `network` and `sprite_training` (the CLI reaches the trainer lazily);
- `champions_gym` is imported only by `cg/serve.py`, `cg/view.py` and `network`, the code that runs in the
  player process;
- `cg` is imported only by `decide/load.py`, and only when the `cg` Player is asked for;
- nothing imports `network`: the player process loads the policy, or lookahead's scorer, by name;
- the `run/watch*` modules import no phone, live, Champions Gym or network code.

`phone` never imports `live`; `battle` never imports `phone`; that boundary is what makes the loop testable
without a phone. `common/setup.py` loads `champions_gym` and torch by name to report their versions; it is the
one place outside those rules.

## Rules enforced by tooling

- Every setting's value is written once, in `config/agent.yaml` (screen regions in `config/screen.yaml`). The
  settings classes (`common/config.py`, `common/config_cg.py`) carry types and checks but no defaults, so a
  missing key is refused like an unknown one; `--set` and `PCSA__` environment variables override a value for one
  run. Measured pixel thresholds stay named constants next to the vision code that uses them.
- `time.*` only in `common/clock.py`; `Path(...).parents` only in `common/paths.py`; `print` only in `cli.py`
  and `common/setup.py`. Files stay under 400 lines and functions under 60 (`tests/unit/test_code_limits.py`;
  the five network files copied from pcsa-former other than `rules.py` are exempt, so they stay comparable with
  their source).
- No side channels: a caller reads returned values or declared protocol methods, never attributes set on the
  callee afterwards.
- Live quirks are recorded in `docs/reference/quirks.md`, not in comments scattered through handlers.

## Resilience model (live play)

Four exception classes, four meanings (`common/errors.py`):

| Class | Meaning | Who handles it |
|---|---|---|
| `Transient` | retry in place with backoff | the device client, the turn pipeline |
| `Recoverable` | restart the session from whatever screen the phone shows | the supervisor |
| `SafetyStop` | the run ends; the next action could leave Ranked Singles or cost the account something | nobody: it propagates |
| `ConfigError` | nothing was done | the CLI |

There is no "refuse to act" path. A decision comes from the first of these that produces one
(`decide/runner.py`), and the record's `degrade` says which:

| `degrade` | Who chose |
|---|---|
| `player` | the Player (Champions Gym) answered in time with a choice the screen offers |
| `builtin` | the Player failed, was late or answered something the screen does not offer: the built-in Player takes the first legal choice |
| `screen` | the built-in Player's choice was not valid either: the first action the screen offers |
| `blind` | the screen offered nothing usable: the first of a fixed list of actions |
| `automatic` | the game plays the turn itself (a locked move); nothing was asked |

Inside Champions Gym there is a second fallback: when the network errs or takes longer than its time limit,
CG's scripted `tower` player decides, and the reply says so (`notes.cg.model.fallback`).

An unknown screen is waited on, backed out of, and finally restarted from; a dropped USB connection is
reconnected; a lost connection to the game is ridden out (`live/reconnect.py`); a player process that dies is
started again and sent the whole battle so far, with the choices already played marked as such. Only a safety
violation ends a run.

## Champions Gym

The dependency is the release wheel pinned in `pyproject.toml` and `tools.lock.json` (0.9.0.dev4; LIVE
contract 0.10, the version in `events/live_ids.py`). `cg/adapter.py` speaks LIVE messages: `battle_start`
with our six sets and their preview, `preview_request`, `events`, `decision_request`, `battle_end`. Before
the first battle it asks for CG's status and refuses to start if CG speaks an older LIVE contract than pcsa
sends, if the model's input layout or contract does not match the installed CG, or if the checkpoint loaded
is not the one configured (`cg/startup.py`).

A replacement is decided before its turn's log page can be read. With `cg.mid_turn_events` on, the battle
messages read from the screen during the turn (`live/midturn.py`) go out as one `screen_messages` message
just before the replace request: every message of the turn so far, converted as its log row would be, with
no HP rows, nothing unread and nothing the event list already holds. They are never part of the event list.
CG answers from a provisional copy of its Battle and drops the copy when the turn's rows arrive. The message
is kept in the decision record's `live.screen_messages` and sent again in its place after a CG restart.

`config/tower.yaml` plays Champions Gym's built-in `lookahead` with its options in the player's name and two
files in `player_args`, `builds` (their sets with counts) and `brings` (their bring rates),
both written by `tools/lookahead_files.py` from `assets/sets/`. `startup.resolved` makes the paths absolute
and stops the start when a file is missing. CG refuses a whole file for one set it cannot read or one
species it does not know, so the tool checks every set with CG and leaves out what fails.

`network/scorer/` is a scorer for `lookahead` (Champions Gym's scorer contract, `contracts/SCORER.md` in its
repository): `pcsa.network.scorer:Scorer`, made from a checkpoint (`assets/models/phase-b-w16-iter-00100.pt`), a
device and a thread count, inside the player process. Lookahead calls it once per searched decision with every
position of its search as the network's observation arrays: one root per world (a guess of their three and their
builds), one leaf per line (a pair of our action and their choice, played on to our next turn), and our replace
requests inside the lines (`between` positions). It returns a value per root and leaf on the scale -1 (a loss) to 1
(a win) and, at the roots, odds of the opponent's 14 actions; with a scorer lookahead searches one turn and scores
each action by the reply odds blended with the worst reply. The network reads the last 16 decisions, so the scorer
asks for a history of 15 (`history`, the default): CG puts each world's 15 earlier requests of ours in the batch,
observed with that world's current builds. Each root and leaf is read as the newest decision of a fresh causal pass
over its window, as the network was trained: a root's window is its world's history and the root; a leaf's is the
last 16 of its world's history, the root, the between positions of its line in order (`prev`) and the leaf
(`network/scorer/windows.py` keeps the keys and values a world's leaves share). With `history: 0` the scorer keeps
its own store of the roots it was shown instead, which misses the requests lookahead answered without a search. With
each answer go the scorer's notes, which CG puts in the reply under `notes.search.scorer.notes` and pcsa keeps in the
decision record: leaves, those after a played replacement, those where we have no choice, the between positions,
the shortest and longest history, and the ms embedding and in the network. Every reply while a scorer is set says
who answered in `notes.search.answered_by` (`scorer`, `single` for one legal action, `fallback`, `none`). When the
scorer's call fails, max damage answers and the reply's `notes.search` is only
`{"answered_by": "fallback", "reason": "scorer: ..."}`; the CG Player logs such a reply, on a turn or replace request
with more than one legal action, as the warning `cg_search_failed` (`adapter.search_failure`), and counts them per
battle (`search_failed` and `search_reasons` in the battle's `cg-summary.json`) and per run (`search_failed` in
`summary.json`). Its `model.py`, `decide.py` and `contract.py` are copies of pcsa-modeling's
(`tests/network/test_scorer_copies.py`). It is switched on: `config/tower.yaml` plays
`lookahead@worlds=5,blend=0.8,rules=1,onemega=1` with `scorer` and `scorer_args` in `player_args`, through Champions
Gym's binding (`champions_gym.scorer`, 0.9.0.dev4 on), and `tests/network/test_scorer_play.py` plays through it.
`startup.resolved` makes `player_args.scorer_args.checkpoint` absolute and stops the start when the file is missing,
when the player's name states a depth CG would not read as 1, or when `scorer_args.history` is not an integer from 0
to 15; the start-up check wants the scorer's `player_status` with no scorer errors, no fallback answers and the
configured checkpoint as its `model_id`. A player process that exits while starting is reported with a pointer to
the scorer's settings.

The player process starts, loads torch and the checkpoint and answers the status in about 1.6 s on the desktop with
a warm disk cache; `cg.start_timeout_s` is 60.

The same `lookahead` checks its guessed builds against what the battle showed without a reveal (Champions Gym's
evidence checks, on by default from 0.9.0.dev4: `choice_lock`, `entry`, `leftovers`, `life_orb`, `rocky_helmet`,
`speed`, and `speedfix`, which repairs a drawn build's nature and Speed points); `checks=0` in the player's name
turns them off. After a gap, an unread row or an anomaly CG records no more facts in that battle.

The `cg` section of `config/agent.yaml` names the transport (`command` for a subprocess, `entry` in process) and,
separately, the Session's `player` and `player_args`. `startup.resolved` takes a relative checkpoint from the repo
root and adds the `rules`, `search` and `choice` sections to the neural policy's arguments; the command line or
the in-process Session's arguments are put together from these fields only when CG is started.

`cg/serve.py` replaces `python -m champions_gym.live` as the player process, with the same flags and the same
one-line-in, one-line-out protocol. It builds the player, wraps it so that it keeps the exact Battle each
request was decided on, and adds two things to each reply's notes: `view`, a snapshot of that Battle, and
`net`, the network's outputs for the decision. It uses CG's public `Session` and `neural.load`; to capture the
Battle a built-in player was asked about it overrides one private method of `Session`, which must be rechecked
when the pinned CG version changes.

`network/policy.py` is the policy CG's neural shell calls. It runs one step of the network per request with
that battle's memory and returns the policy; the belief heads run in the same forward pass and change no
other output.

`network/choosing.py` applies the choice rule (`cg.choice`) to the matrix at turn requests.
`network/search.py` (the tree), `network/worlds.py` (the guesses of their hidden team) and
`network/searching.py` (the policy's side) are the optional decision-time search (`cg.search`, off by default;
Champions Gym 0.5.0). With search on, `startup.resolved` lifts the shell's time limits above the search time.
`cg/serve.py` hands the policy the request's `deadline_ms` and the Session's `game`: a function that builds an
engine game at the open request from one guess at the opponent's three Pokémon. At a turn request the
policy, after its own forward pass and the rule masks, samples the guesses from its belief outputs, runs one
tree per guess (simultaneous moves, regret matching from the network's priors, the network's value at new
nodes, each with the memory of its path) and returns the log of the averaged root strategy as its scores, so
the shell's argmax plays the search's pick. Any failure, too little time or too few simulations leaves the
network's scores as they were; the reason is in `net.search.why`.

## Output

Everything the package writes lives under `output/` (`common/paths.py`). A run is
`runs/<timestamp>-<name>/`:

| File | What |
|---|---|
| `manifest.json` | seed, player and its parameters, config, source and asset hashes, device |
| `events.jsonl` | one line per thing that happened: observations, decisions, turns, battle starts and ends, rank |
| `state.json`, `summary.json` | counts and rank history |
| `frames/` | every captured frame |
| `cg/`, `cg-start.json`, `cg-stderr.log` | Champions Gym's own logs and its start-up status |
| `battle-N/battle.json`, `battle_log.txt`, `log.jsonl`, `log-frames/` | the battle's outcome and teams, the log as text, the OCR'd rows, the log captures |
| `battle-N/events.json`, `cg-messages.jsonl` | the LIVE events sent, and every message to and from CG |
| `battle-N/team_preview.json` | the preview read, the picks, and under `cg` the network's preview outputs |
| `battle-N/decisions/NNNN-<kind>.json` | one record per decision |

### The decision record (`pcsa-decision/4`)

`live/decision_record.py` writes it: the choice and the order (`"/choose move meteormash mega"`,
`"/choose switch Primarina"`), the legal list, `degrade` and its reason, timings, what the screen offered
(`offer`), the hints, the rows read and the LIVE events sent for this decision, and `notes`. For a Champions
Gym decision `notes.cg` is the reply's notes:

```
action, kind, legal, player, turn, anomalies, corrections
model   {fallback, ms, reused, slow, value}
view    the Battle the player decided on:
        turn, kind, picks, opp_preview, own[6], opp[6], weather, fields, side, opp_side
        each member: species, form, hp (0..1), fainted, status, boosts, effects, moves [[id, pp]],
                     item (null unknown, "" gone), ability, types, active, revealed
net     the network's outputs (absent on a fallback or a replayed request):
        value, tau, pi[11], score[11], rows[11], cols[13], p_opp[13], matrix[11][13],
        closed (our actions a rule mask closed), opp_seen[4] (belief_slots checkpoints only: which of
        their move columns were shown; the others are named by the belief head),
        choice (turn requests with an active cg.choice): rule, top_ours, top_theirs, blend, model_pick,
                pick, changed, scores[11],
        search (turn requests with cg.search.enabled): used, why (when the model's answer stood), sims,
                worlds, dropped, dropped_why, depth, nodes, batches, ms, budget_ms, model_pick, pick, changed,
                strategy[11], visits[11], q[11][13] (the root's payoff table by network column, null where
                no guess had that pair), p_them[13], p_other (their play outside the columns),
                stopped (time, sims, clear: one action well ahead, even: the best two level),
        belief[6]: species, brought, lead (preview only), item [[id, p] x3], ability [[id, p] x3],
                   moves [[id, p] up to 8]
```

All ids are Champions Gym's string ids, the ones `assets/game/cg/*.json` is keyed by. The numeric ids the
network uses are decoded with `assets/game/cg/vocab.json`, written from CG's data tables by
`tools/data/cg_vocab.py`.

`tools/replay_run.py` rebuilds these records for a recorded run from its saved CG messages, with no phone.

## The dashboard (`pcsa watch`)

A local page over one run folder, in `run/watch*.py` with its page in `run/static/` (plain HTML, CSS and
JavaScript; standard-library HTTP server on 127.0.0.1; no torch, no Champions Gym, no phone or adb import).
It only reads what a run already writes: `events.jsonl` (read incrementally, up to the last complete line),
`manifest.json`, the newest file in `frames/`, and per battle `decisions/NNNN-<kind>.json`,
`team_preview.json` and `battle_log.txt` (or `log.txt`). A file that is missing or half written leaves its
panel empty until it lands.

| Module | What it gives the page |
|---|---|
| `watch.py` | the server, the run and frame discovery, the top bar |
| `watch_events.py` | the record, win rates, rating, battle list and warnings |
| `watch_decisions.py` | the decision rows and the player's notes in the shape the page reads |
| `watch_matrix.py` | the decision matrix: the network's 11 x 13 with each of their moves folded with its Mega variant into the page's 11 x 9, weighted so that every row's score is unchanged |
| `watch_view.py` | the two teams, the field and the battle summary from `view` |
| `watch_search.py` | for CG's `lookahead` player (`notes.cg.search`): its scores and one-turn matrix merged over its worlds into the page's matrix, the worlds' builds as the opposing cards' guesses, and the worlds list; used when the record has no `net` |
| `watch_belief.py` | the belief per opposing member; a revealed fact replaces it |
| `watch_names.py` | written names from the team sheet and Champions Gym's tables |
| `watch_log.py` | the battle log as turns |
| `watch_battle.py` | puts the battle's panels together |

The page polls `/api/state` (`?battle=N` pins a battle) once a second and `/api/frame` when the frame changes.
A run whose records carry no `view` shows its record, rating, log and decision list; the teams, field and matrix
panels say so in one line. What the page shows is described in `docs/dashboard.md`.

## Device independence

Regions are fractions of the game viewport (`config/screen.yaml`). The per-phone profile from
`pcsa calibrate` says where the viewport sits in the captured frame and how rows are pitched. Labelled
controls are located by OCR at runtime; the configured rectangle is the search window and the fallback.
Verified on one device so far; a second phone's frames must join the perception corpus before support for
other aspect ratios counts as verified.

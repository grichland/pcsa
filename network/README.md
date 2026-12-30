# Training the network

This folder trains the network that pcsa plays with (`pcsa.network.scorer`, checkpoints in `assets\models`). It is
part of the pcsa repository and runs in pcsa's own environment: nothing to install beyond

```
uv sync --extra torch
```

The network's code (model, input contract, action choice, checkpoint loader) is pcsa's, in
`src\pcsa\network\scorer`; this folder holds only what training adds.

## Tune on the live battles

```
.\run.ps1 live python finetune_live.py
```

Tunes the opponent-action head on what real opponents did in pcsa's recorded Reg M-D battles (the owner, 7 Dec 2026).
`live_rows.py` builds the rows at training time: every clean turn decision, the network's input in the world with
the three they really brought and their reviewed builds, and the action their active then took.

- Clean: a battle is used up to its first fallback, overruled order, decision without the log, gap turn, turn the
  game played otherwise than ordered, turn played without a request or turn missing from the log; the rest is thrown
  away, and a decision needs the next turn's request to be clean too.
- No row for a turn that was no free choice: under Encore, locked into Outrage, the second turn of a two-turn move.
- The true builds' moves are sorted by id. The store lists the moves they used in the battle first, and a move not
  yet shown is numbered by its place in the build, so the store's order told the answer (73% of the first uses sat
  in the first unshown slot; sorted, 28%, where chance is 30%).

There is no held-out set: training stops once the network names what they did in 90% of the rows, or when that share
has not risen for 15 epochs. Only `opp_query` trains (`--train query`), so the value and the matrix are exactly the
starting network's; our own policy still moves, because it weighs the matrix by their odds. The target is smoothed
(`--smooth 0.05`) so the odds do not go to 1. It runs on the GPU within half its memory. The result is
`..\assets\models\<start>-live-<rows>.pt`, with the numbers in `runs\live\`.

Second run, 7 Dec, from `ladder-trained-00600.pt`: 2,286 rows from 344 battles, top-1 51.0% to 89.7%, the mean odds
of what they did 0.45 to 0.74, stopped after 222 epochs with the best one, epoch 207, kept (740 s, `--lr 3e-3`: at
3e-4 `opp_query` alone had reached 53.8% after 40 epochs). Value and matrix unchanged; our policy's first action
changed in 13.8% of the rows, its first two in 21.7%. Their top action has odds above 0.9 in 782 rows (473 with the
starting network). The first run (`...-live-02377.pt`: 2,377 rows, `--train head`, 90.1%) had the three faults above
and moved the matrix (0.060 a real cell; our first action changed in 18.0% of the new rows); on the new rows it
names 79.7%, with odds above 0.9 in 1,344.

Third run, 9 Dec, from `ladder-trained-00600.pt` on Champions Gym 0.9.0.dev17's observations
(`...-live-03363.pt`): 3,363 rows from 503 battles (483 with rows), top-1 49.7% to 82.0%, the mean odds of what they
did 0.44 to 0.66, stopped by `--max-epochs 200` (that day's time limit: the 90% target was not reached and top-1 was
still rising), the best epoch, 192, kept (879 s). Value and matrix unchanged; our policy's first action changed in
13.1% of the rows, its first two in 19.7%. Live play uses it from 9 Dec (the owner). A new Champions Gym version or
a builds sweep changes every battle's cache key, so all the rows are rebuilt: about a second a decision in one
process, or `live_rows.py --workers 12` (676 battles in 202 s on 11 Dec).

Held out, 11 Dec, on Champions Gym 0.9.0.dev20: the 9 Dec network named 82% of its own rows but 37.9% of the 168
battles played after them (top-3 73.3%, log-loss 2.53), worse than the untuned base (48.7%): it had memorised its rows.
`finetune_live.py --holdout 0.2` now keeps the most recent 20% of battles out of training (130 battles, 898 rows) and
keeps the epoch of lowest log-loss on them. Fourth run (`...-live-held-lr5e-3.pt`, from `ladder-trained-00600.pt`,
`--lr 5e-3`, 3,637 training rows): held-out loss was lowest at epoch 3, when held-out top-1 was 50.3% (base 49.4%),
top-3 83.9% (82.5%) and log-loss 1.34 (1.73); by epoch 18 the training rows reached 57% and the held-out rows fell to
47.7%. The gain on new games is small: most of what the rows teach beyond a few epochs is the battles themselves.
Live play used a fifth run (`...-live-all-3ep.pt`, the owner, 11 Dec): from `ladder-trained-00600.pt`, 3 epochs
at `--lr 5e-3` on all 4,535 rows with the last epoch kept (`--keep-last`): top-1 49.5% to 50.6%, top-3 84.7% to
85.1%, log-loss 1.69 to 1.31; value and matrix unchanged, our first action changed in 10.9% of the rows.

Since 14 Dec live play uses `ladder-trained-00600-live-teams-00040.pt`: iteration 40 of a league run from
`ladder-trained-00600.pt` on the ladder teams pcsa met live (lr 1e-4, 10% of games branched and finished by the
network). Against 18 scripted players (5,400 games each way) guessed builds rose from 65.9% to 69.1%, true builds
71.4% to 71.7%. Its opponent head is not tuned on live turns. The run was stopped at iteration 53 of 100; iteration 50 scored
68.5% with guessed builds, below iteration 40.

Since 22 Dec live play uses `live-1221-iter-00040-live-1222.pt`: iteration 40 of the live-1221 league run with its
opponent head tuned on the 103 battles of 21-22 Dec that iteration 40 played (after the 22 Dec builds sweep): 794
rows from 102 battles, 3 epochs at `--lr 5e-3`, `--train query`, the last epoch kept, no hold-out. On those rows
top-1 43.0% to 45.8%, top-3 83.3% to 87.0%, log-loss 1.50 to 1.30; value and matrix unchanged, our first action
changed in 4.7% of the rows. Champions Gym had not yet taken in that sweep's pools.

Since 26 Dec live play uses `live-1221-iter-00040-live-1226.pt`: the same iteration 40 with all three opponent parts
tuned (`--train head`: query, move, switch) on the last 500 battles (22 Dec 19:52 to 26 Dec), on Champions Gym 1.2.0
after the 26 Dec builds sweeps: 3,244 rows from 443 battles (35 battles after 26 Dec 13:52 were not in the store),
3 epochs at `--lr 5e-3`, the last epoch kept, no hold-out. On those rows top-1 42.9% to 56.4%, top-3 85.1% to 90.3%,
log-loss 1.48 to 1.17; value unchanged, the matrix moved 0.086 on average, our first action changed in 18.4% of the
rows. Not measured in play before the switch.

That model lost a game the same evening by expecting a switch that never came (Leaf Blade into a Steel/Dragon at 9%),
so live play moved to `live-1221-iter-00040-live-1226q.pt`: iteration 40 with only the query part tuned
(`--train query`) on the 103 battles of 21 Dec plus the last 500: 4,043 rows from 546 battles, 3 epochs at
`--lr 5e-3`, the last epoch kept, no hold-out. On those rows top-1 43.0% to 49.1%, top-3 84.8% to 87.1%, log-loss
1.48 to 1.29; value and matrix unchanged, our first action changed in 7.5% of the rows. Replayed on that turn it
picks the knockout, as the 22 Dec model does.

Since 29 Dec live play uses `cg-1.3.0-pretrain.pt`, the pre-train refreshed for Champions Gym 1.3.0
(`.claude/skills/pretrain-refresh`). It starts from `cg-1.1.0-pretrain.pt` (iteration 40 of the live-1221 run) and
played 16 of 30 planned iterations of 9,000 games on the swept teams, stopped there on the owner's word: tower, max
damage and max damage best matchup at 10% each, the frozen base 35%, the human clone 35%, shares moving toward the
opponents it loses to (`--share-focus`), 10% of games copied, learning rate 1e-4 falling toward 1e-6 (5e-5 at the
stop). The clone (`clone-cg-1.3.0.pt`) is the base with every part trained for 10 epochs on the last 1,000 battles:
6,954 rows from 990 battles, top-1 85.9%, top-3 98.7% on those rows. In training games the win rate against the
base went from 50.3% (iteration 1) to 52.9% (iteration 16), against the clone 68.6% to 68.3%. No opponent parts were
tuned on live games, and it was not gated or measured in play before the switch.

## Search teams by play

```
.\run.ps1 teams python team_search.py --candidates ladder --rounds 2
```

Ranks teams by win rate over rounds of games, the best tenth kept each round (the owner, 7 Dec 2026). The network
plays both seats without search, each seeing the other's true build; the candidate's three are picked by the gym's
`tower`, the opponent (a team pcsa met on the ladder) brings what it brought when seen. `--candidates ladder`: the
candidates are the ladder teams themselves; the default makes random teams from the gym pool's sets; a
`runs\team_search\<name>\candidates.json` written by hand tests designed teams. The result is `top.json` there.

## Train

```
.\run.ps1 train python train.py
```

With no arguments this starts from the most trained network in `..\assets\models` as run `league`, or goes on with
that run after its last finished iteration if it exists already. `python train.py --help` lists the rest; the usual
ones are `--name`, `--iterations` (default 200) and `--start <file.pt>`. Games draw their teams from
`trainer\data\seen_teams.json` (`--teams ladder`, the default): only the teams pcsa met on the Reg M-D ladder, one
per battle, every team equally likely, written by `tools\builds_export.py` from the reviewed builds. `--teams seen`
plays `trainer\data\teams.json` instead (the gym's pool, then those ladder teams), where `--seen-share 0.5` makes half
of each seat's draws a ladder team; `--teams pool` plays the gym's shipped pool alone. A resumed run keeps its own
teams setting unless `--teams` is given.

Each iteration:

- 9,000 games, the learner in one seat and one of its five kept snapshots in the other; the more it loses to a
  snapshot, the more games against it. No scripted player and no copy of the present learner is an opponent.
- A PPO update on those games (reward +1 / -1 at the end only, 3 passes, learning rate 5e-5).
- Every 10 iterations: a new snapshot, a kept checkpoint `iter-*.pt`, and 300 greedy games against every scripted
  player of the gym (`champions_gym.BUILTIN_PLAYERS`), once with the opponent's true builds and once with guessed
  ("heuristic") builds.

Two things in training still use a scripted player: about a quarter of a turn per game is copied and every pair of
actions played to the end, 80% of the time by `tower`; and about 9% of the trained rows see guessed builds instead of
the true ones. Both are settings (`--branch-per-game`, `--finishers`, `--heuristic-per-seat`).

A run writes `runs\<name>\` (`metrics.jsonl` with every number, `last.pt`, snapshots, `iter-*.pt`) and keeps the
games of every iteration under `data\<name>\`. Neither is in git. To hand a network on, copy an `iter-*.pt` into
`..\assets\models` and commit it there; a checkpoint records how many iterations of training are behind it, through
every run it came from, and that count decides which network is "the most trained".

The defaults are sized for a machine with 32 GB of memory and an 8 GB graphics card: three collector processes
(`--collectors`), 512 games in flight each (`--envs`), 8 threads each (`--threads`).

## Evaluate

```
.\run.ps1 eval python evaluate.py                                   # the most trained network in assets\models
.\run.ps1 eval python evaluate.py --checkpoint runs\league\last.pt --opponents tower,lookahead
```

## Running things

`.\run.ps1 <name> <program> <arguments>` runs a job in its own window with a log (`logs\<name>-<time>.log`, last
line `[exit N]`); `python` is pcsa's environment. `.\wait.ps1 <log>` waits at most two minutes and prints the tail.
Read a running job's progress from `runs\<name>\metrics.jsonl`, not from its log. Without the window:
`..\.venv\Scripts\python.exe train.py`.

```
.\run.ps1 tests python -m pytest
```

## Files

| Path | What |
|---|---|
| `train.py`, `evaluate.py` | the two entry points |
| `trainer\league.py` | the iterations: opponents, snapshots, PPO update, evaluations, going on with a run |
| `trainer\collect.py`, `workers.py` | playing the games, game copies, guessed-build sequences; collectors side by side |
| `trainer\data.py` | the shard format (documented at the top of the file), loading, batches of whole sequences |
| `trainer\losses.py`, `train.py` | the loss, one gradient step, checkpoints, the newest network in a folder |
| `trainer\builds.py`, `make_build_table.py` | the guessed build per preview slot, and its table (from the gym's pool) |
| `trainer\evaluate.py`, `policy.py` | greedy play against a scripted player with true or guessed builds |
| `tests\` | the tests |

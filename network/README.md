# Training the network

This folder trains the network that pcsa plays with (`pcsa.network.scorer`, checkpoints in `assets\models`). It is
part of the pcsa repository and runs in pcsa's own environment: nothing to install beyond

```
uv sync --extra torch
```

The network's code (model, input contract, action choice, checkpoint loader) is pcsa's, in
`src\pcsa\network\scorer`; this folder holds only what training adds.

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

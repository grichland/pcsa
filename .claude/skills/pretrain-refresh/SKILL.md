---
name: pretrain-refresh
description: Refresh the pre-trained network so it stays current with the newly swept teams. Use after a builds sweep has been ingested by a Champions Gym release and that release is installed, when the owner asks to update the pre-train, refresh the network, or "run the pre-train recipe".
---

# Pre-train refresh

Every Champions Gym release that takes a builds sweep is a chance to refresh the pre-trained network. The new
pre-train starts from the most recent one and plays the release's teams against a fixed set of opponents.

## What the owner wants (29 Dec 2026)

- **The base is the most recent pre-train**, named by the Champions Gym version it was trained on:
  `assets/models/cg-<version>-pretrain.pt` (first one: `cg-1.1.0-pretrain.pt`). On gym 1.3.0 the base is the latest
  pre-train from before 1.3.0, and the result is `cg-1.3.0-pretrain.pt`.
- **Optional per release:** the owner decides each time whether the pre-train is refreshed.
- **Opponents, starting shares:**

  | Share | Opponent |
  |---|---|
  | 10% | tower |
  | 10% | max damage |
  | 10% | max damage, best matchup |
  | 35% | the base pre-train, frozen |
  | 35% | the human clone (below) |

  Opponents that give the learner the most trouble get more games, the others fewer (`--share-focus`).
- **Human clone:** the base pre-train, every part trained to name what real opponents did in the last 1,000 recorded
  games, aiming at a 100% match. It is made before the pre-train, each time.
- **50 iterations, 10% of games copied.**
- **Gate:** 10 minutes head to head against the base on the newly swept teams; offer it at 52% or more. Switching
  live play, and any live fine-tune on top, is the owner's call (`live-finetune`).

## Rules

- **Training starts only on the owner's go.** A question about it is a question.
- No run during live play without the owner's word; then at below-normal priority. Check first:
  `Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'agent\.ps1|pcsa(\.exe)?"? run|cg\.serve' }`.
- Under 28 GB. The training run gets a visible window; everything else is hidden with a log.
- Never touch the phone. Never edit Champions Gym. Keep every file a run writes.
- Don't edit files under a run that reads them (`trainer/data/*.json`, the trainer code).

## Steps

Run from `network\` with `..\.venv\Scripts\python.exe`. `<new>` is the installed Champions Gym version, `<base>` the
most recent `cg-*-pretrain.pt`.

1. **Check the inputs.** The installed gym (`pyproject.toml` pin) is the release that took the latest sweep;
   `trainer/data/seen_teams.json`, `teams.json` and `build_table.json` are that sweep's. Say which sweep, which
   release, which base. If `cg-<new>-pretrain.pt` already exists, ask before making another.
2. **Clone.** Rows of the last 1,000 battles, every part trained, toward a 100% match:
   `..\.venv\Scripts\python.exe -u finetune_live.py --start ..\assets\models\<base> --last 1000 --train all --target 1.0 --patience 30 --max-epochs 600 --lr 1e-3 --smooth 0.05 --batch 64 --seed 7 --workers 12 --name clone-cg-<new>`
   - It rebuilds stale rows first (minutes with 12 workers) and stops when top-1 has not risen for 30 epochs.
   - Report the match it reached from `runs/live/clone-cg-<new>.json` (`after.top1`), the battles and rows used and
     left out. 100% may be out of reach: the same position can be followed by different actions. Report the number;
     the owner decides whether it is enough before step 3.
3. **Train**, in a visible window:
   `..\.venv\Scripts\python.exe -u train.py --name pretrain-cg-<new> --start ..\assets\models\<base> --iterations 50 --games 9000 --teams seen --self-share 0 --snapshot-share 0.35 --snapshot-every 1000 --fixed "base=..\assets\models\<base>" --clone ..\assets\models\clone-cg-<new>.pt --clone-share 0.35 --builtin tower=1,max_damage=1,best_matchup_max_damage=1 --share-focus true --branch-per-game 0.1 --finishers match=1 --lr 1e-4 --lr-end 1e-6 --lr-decay-iterations 50 --eval-every 10`
   - Check `runs/pretrain-cg-<new>/config.json` against the table before the first iteration ends; check the exact
     spelling of `--fixed`, `--builtin` and `--finishers` with `train.py --help` and an older run's `config.json`.
   - `--snapshot-every 1000` keeps the run's own snapshots out. The copy made at the start (`snap-00000`) is the
     base itself and shares the 35% with `base`.
   - One iteration is 9,000 games, 5 to 6.5 minutes on the desktop: about 5 hours.
   - Learning rate 1e-4 falling to 1e-6 is the last recipe's; the owner has not set one for this recipe.
   - Watch `metrics.jsonl` in short reads (never `tail -f`); every wait at most 2 minutes.
4. **Gate.** `evaluate.py`, the last iteration against `<base>`, on the swept teams, stopped at 10 minutes; report
   the finished games. 52% or more: offer it.
5. **Keep it, on the owner's word:** copy `runs/pretrain-cg-<new>/last.pt` to
   `assets/models/cg-<new>-pretrain.pt`, add a paragraph to `network/README.md`, commit the model, the clone and
   its JSON with the numbers in the message, push (fetch and rebase first).
6. **Report:** sweep, release, base; the clone's match; per opponent the win rate at the start and the end and its
   share at the end (`metrics.jsonl`); the gate; the ten best teams (`runs/.../top_teams.json`); hours.

## Lessons

- 29 Dec 2026, first run (cg 1.1.0 base to cg 1.3.0):
  - **The clone's rows are built with the live scorer's checkpoint from `config/agent.yaml`.** When that file is
    missing or is not the base, set `PCSA_ROWS_CHECKPOINT=..\assets\models\<base>` before `finetune_live.py`.
  - **The owner capped the clone at 10 epochs** (`--max-epochs 10 --keep-last`): top-1 85.9%, top-3 98.7% on its
    6,954 rows (990 of the last 1,000 battles; 10 were not in the builds store). 25 epochs reached 97.3%.
  - **The owner cut the run to 30 iterations, then stopped it at 16** and promoted `last.pt`. Stopping loses only
    the iteration in play: `last.pt`, `league.json` and the team tables are written after every iteration, and the
    same command continues the run. An iteration of 9,000 games took about 7 minutes.
  - The run also used `--clone-sharpen 4 --fair-floor 0.25`. Against the base the win rate in training games went
    from 50.3% to 52.9%, against the clone 68.6% to 68.3%; the shares moved to base 28%, snapshot 28%, clone 25%.
  - **No gate was run**: the owner promoted it directly. `last.pt` holds the optimizer (8.8 MB); save the network
    alone for `assets/models` (`train.load` then `train.save(path, net, None, extra)`, 2.9 MB).
  - Write the console log with `Out-File -Encoding utf8 -Append`, not `Tee-Object` (UTF-16, unreadable by grep);
    the training window is then blank, so open a second window that polls the log.
  - Don't edit `config/agent.yaml` while the row builder runs: it re-reads the config and stops on an unknown key.

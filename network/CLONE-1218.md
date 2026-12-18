# Train our network against the clone: step-by-step plan

For whoever runs the training on the other computer. Follow the steps in order. Commands are PowerShell.
Written 18 Dec 2026 on the laptop, where the clone was made and the training was not run.

## What this is

The **clone** is a copy of our network tuned to do what real ladder opponents did in pcsa's 1,501 recorded battles
(10,781 of their turns). In training it plays the other seat: at each turn it is asked, in our seat's view of the
game, what the opponent will do, and it plays that.

The run trains our network (the **learner**) by playing games where:

- the learner always plays **our own team** (the last team in `trainer\data\clone_teams.json`), a random three;
- the other seat plays one of the **1,414 ladder teams pcsa met**, bringing the three it was seen to bring;
- 75% of the games are against the clone, 25% against earlier copies of the learner;
- opposing teams the learner loses to are drawn more often.

It is 100 iterations of 9,000 games on the graphics card. Every 10 iterations it keeps a checkpoint.

**Which team is "our own team".** The file holds the team on the phone since the afternoon of 18 Dec: **Dragonite,
Gholdengo, Greninja, Ceruledge, Primarina, Golisopod.** The owner chose it for this training on 18 Dec. Every
battle from 17 Dec 11:17 to 18 Dec 14:35 was played with another team (Primarina, Basculegion, Archaludon,
Gallade, Salamence, Golisopod), and the win rates in this note were measured with that one. If the owner changes
the phone's team again, the file must be remade on the laptop after a battle with the new team (`cd network`, then
`..\.venv\Scripts\python.exe make_clone_teams.py`) and pushed before the run starts.

## Which clone

Two clones are made. **The run below uses the first.** To use the other, change the one `--clone` file name in step 4.

| Clone | Names their move, on the turns it was fitted to | Names their move, in battles it never saw | Our network wins against it |
|---|---|---|---|
| `clone-human-4ep-1218.pt` (4 gentle passes) | 62.3% (top three 92.2%) | 53.0% (top three 87.3%) | 55.0% |
| `clone-match90-1218.pt` (12 passes, to 90%) | 90.6% (top three 99.3%) | 47.4% (top three 81.1%) | 62.1% |
| untuned network, for comparison | 49.1% (top three 84.8%) | 48.5% (top three 83.8%) | |

- "Battles it never saw": the same recipe fitted with the newest 291 battles (2,301 turns) kept out, then scored on
  them. The logs are `logs\clone-try-a-20261218.log` and `logs\clone-all-holdout-20261218.log` on the laptop.
- "Our network wins": the network live play uses, without search, against the clone on the ladder teams, 1,000
  games each, the clone's odds sharpened by 4. It was measured with the earlier team (the one with Basculegion).
- Every game of the training is a battle the clone never saw, so the middle column is how human its play is there.
  Past 4 passes the clone learns the recorded battles by heart and names fewer moves in new ones.
- Real opponents themselves are not that repeatable: on turn 1, the same opposing lead with the same four moves
  and item against the same lead of ours made its most common choice about 72% of the time.

## Step 1. Get the files onto the computer

1. The computer needs Windows (64-bit), an NVIDIA graphics card (8 GB is enough) and `uv`.
2. Get the repository: `git clone https://github.com/grichland/pcsa.git`, or `git pull` in a checkout.
3. Check the clone work came with it. From the repository root:
   ```
   Test-Path network\tests\test_clone.py, network\trainer\data\clone_teams.json, assets\models\clone-human-4ep-1218.pt, assets\models\clone-match90-1218.pt
   ```
   All four must print `True`. If any prints `False`, the clone work is not pushed yet: **stop and tell the owner.**
4. Copy this file from the laptop (it is not in git) to any folder on the computer:
   `C:\Users\grich\Code\poke-champions-gym\.claude\worktrees\leads\dist\champions_gym-0.9.0.dev21+leads3-cp312-cp312-win_amd64.whl`

## Step 2. Set up the environment

From the repository root:

```
uv run pcsa setup --with torch
uv pip install --python .venv\Scripts\python.exe --no-deps --reinstall <the folder of step 1.4>\champions_gym-0.9.0.dev21+leads3-cp312-cp312-win_amd64.whl
.venv\Scripts\python.exe -c "import champions_gym, torch; print(champions_gym.__version__, torch.cuda.is_available())"
```

The last command must print `0.9.0.dev21+leads3 True`. The first command installs an older gym (dev20); the
second replaces it with the build the clone was made on. **After this, do not use `uv run` again**: it puts the
older gym back. Every command below uses the environment's own Python.

## Step 3. Run the tests

```
cd network
..\.venv\Scripts\python.exe -m pytest tests\test_clone.py -q
```

It must end with `4 passed`. If not, stop and report the output.

## Step 4. Start the run

From `network`:

```
.\run.ps1 train-clone1218 python train.py --name clone-1218 `
  --start ..\assets\models\ladder-trained-00600-live-all-3ep.pt `
  --clone ../assets/models/clone-human-4ep-1218.pt --clone-share 0.75 --clone-sharpen 4 --snapshot-share 0.25 `
  --teams trainer/data/clone_teams.json --agent-teams 1 --picker random,observed:tower --team-focus 1.5 `
  --iterations 100 --lr 1e-4 --eval-opponents tower,lookahead,max_damage
```

- It opens the job in its own window and prints the log's path. Keep that path.
- `--start` is the network live play uses, so every gain is measured against it.
- It uses 3 collector processes of 8 threads each. On a computer with fewer than 24 logical processors add
  `--collectors 2 --threads 4`; this only changes the speed.
- Run nothing else heavy on the computer meanwhile.

## Step 5. Check it started

```
.\wait.ps1 <the log path>
```

The log's first line must read `new run clone-1218: from ..\assets\models\ladder-trained-00600-live-all-3ep.pt (600
iterations of training behind it); 723727 parameters on cuda`. If it says `going on with` or `cpu`, close the
job's window and report.

About five minutes later the line `iteration 0: tower/true ... ` appears: six win rates, 300 games each. **That line
is the baseline to beat.** On the laptop, with the earlier team and from a network that differs only in its
opponent head, it was tower 0.710 / 0.667, lookahead 0.558 / 0.515, max_damage 0.697 / 0.663 (true builds /
guessed builds). With the team now in the file the numbers will differ; there is no laptop figure for it.

## Step 6. Watch it and report

- Progress is in `runs\clone-1218\metrics.jsonl`, one line per finished iteration. Read that, not the log.
- Time the first finished iteration and tell the owner the estimate for 100. It was never timed: the laptop
  crashed in iteration 1.
- Each line holds `results` (the learner's score and games against `clone` and against its snapshots) and `teams`
  (against the ladder teams it has met 8 times or more: the mean win rate, the lowest, how many are below 50% and
  below 60%, the worst).
- Every 10 iterations the line also holds `eval` (the six win rates again), and the run keeps
  `runs\clone-1218\iter-000N0.pt`.
- At each evaluation tell the owner: the six win rates beside the baseline, the win rate against the clone, and
  the `teams` numbers. The aim is a high win rate against the clone with few teams below 50%, while the six
  evaluation rates do not fall.

## Step 7. If it stops early

- The log's last line is `[exit 0]`: it finished. Go to step 8.
- `[exit N]`, N not 0: report the log's last 30 lines and stop.
- The computer crashed or the window was closed (no `[exit` line):
  - `runs\clone-1218\league.json` exists: an iteration finished. Start again with the step 4 command **without the
    `--start` line**. It goes on after the last finished iteration with the same settings.
  - It does not exist: rename `runs\clone-1218` and `data\clone-1218` (add `-crashed`), and run step 4 again in
    full.

## Step 8. When it ends

1. Copy these back to the laptop, into the same places: `runs\clone-1218\iter-*.pt`, `runs\clone-1218\metrics.jsonl`,
   `runs\clone-1218\config.json` and the log. `data\clone-1218\` (the games) is large and stays.
2. Report to the owner the evaluation of every kept checkpoint beside the baseline.
3. **Do not** copy a checkpoint into `assets\models`, change `config\agent.yaml`, commit or push: the owner decides.

## Step 9. On the laptop, afterwards

The recorded battles are only on the laptop, so the last checks run there, from `network`:

1. How each kept checkpoint calls our real battles, beside the network live play uses:
   ```
   ..\.venv\Scripts\python.exe real_check.py ..\assets\models\ladder-trained-00600-live-all-3ep.pt runs\clone-1218\iter-00050.pt runs\clone-1218\iter-00100.pt
   ```
   Today's network says we win 60.0% of the recorded positions where we won 45.0% (brier 0.2351, auc 0.723; at a
   rating of 1880 and above: 60.5% said, 37.9% won, brier 0.2647). A better network has a lower brier and a higher
   auc, most of all on the newest fifth and at 1880 and above.
2. The best checkpoint's opponent head is then tuned on the real turns again (4 gentle passes), because training
   against snapshots pulls it away from them:
   ```
   ..\.venv\Scripts\python.exe finetune_live.py --start runs\clone-1218\iter-000N0.pt --train query --lr 5e-3 --max-epochs 4 --keep-last --target 2 --name clone-1218-iter-000N0-live
   ```
3. The owner decides whether it plays live.

## Files

| Path (from `network`) | What |
|---|---|
| `..\assets\models\clone-human-4ep-1218.pt` | the clone the run uses |
| `..\assets\models\clone-match90-1218.pt` | the clone fitted to 90% of the recorded turns |
| `..\assets\models\ladder-trained-00600-live-all-3ep.pt` | the network live play uses: the learner's start |
| `trainer\data\clone_teams.json` | the ladder teams pcsa met, with what they brought, then our team last |
| `make_clone_teams.py` | writes that file on the laptop (it reads our team from the newest recorded battle) |
| `trainer\league.py`, `trainer\collect.py` | the clone opponent, our-team seat, team focus |
| `finetune_live.py` | makes a clone; `runs\live\clone-*.json` on the laptop hold how each was made |
| `real_check.py` | step 9's check against the recorded battles |
| `tests\test_clone.py` | the tests of step 3 |
| `runs\clone-1218\`, `data\clone-1218\`, `logs\train-clone1218-*.log` | the run's output (never in git) |

Other clone files on the laptop are earlier attempts and are not used: `clone-live-all-4ep-1218.pt` and
`clone-holdout-1218.pt` (only the opponent head tuned), `clone-all-holdout-1218.pt` (the 90% recipe with battles
kept out), and `runs\clone-1218-crashed-20261218\` (the first attempt, cut off by the laptop's crash).

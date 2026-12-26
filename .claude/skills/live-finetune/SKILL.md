---
name: live-finetune
description: Fine-tune the network's opponent-prediction part on what real opponents did in pcsa's ladder battles, starting from the pre-trained network, and (on the owner's word) switch live play to it. Use after a builds sweep has been ingested by Champions Gym and installed, when the owner asks for a fine-tuned or live-tuned model, or for "the same fine-tuning we did".
---

# Live fine-tune

Teaches the network to predict what ladder opponents actually do, from our recorded battles. Run it **after** a
builds sweep **and** after the Champions Gym release that ingested the sweep's pools is installed: the training rows
are built from the reviewed builds and replayed through the installed Champions Gym, so doing it earlier trains on
the old picture and is thrown away by the next install.

## What the owner wants

- **Start from the pre-trained network**, `assets/models/ladder-trained-00600.pt`, not from the live one, and tune
  only the opponent head on the high-quality games (owner, 9 Dec 2026: "start with a pre-trained model then fine
  tune the opponent head on high quality games"). Each new model is a fresh tune of that base on all rows to date.
- **The recipe is the one that made `ladder-trained-00600-live-all-3ep.pt`** (owner, 20 Dec 2026: "make it follow
  this recipe"; the network that reached 2,030): **3 epochs at `--lr 5e-3` on all live rows, the last epoch kept, no
  hold-out.** The 11 Dec held-out runs are why it is 3 epochs: the 9 Dec network trained 192 epochs, named 82% of
  its own rows and 37.9% of the battles after them, worse than the untuned base; held-out loss was lowest at epoch
  3. A hold-out run (`--holdout 0.2`) is now only a check to make when asked, not the model that ships.
- Only `opp_query` trains (`--train query`): the value and the matrix stay exactly the base network's. Our own
  policy still moves a little, since it weighs the matrix by their odds; the report gives how often.
- Live play changes only when the owner says so.

## Rules

- **No GPU and no heavy CPU during live play.** Check first that no run is going:
  `Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'agent\.ps1|pcsa\.exe"? run|cg\.serve' }`
  must list nothing. If a run is going, wait for the owner to stop it (between battles), or ask.
- Never touch the phone. Never edit Champions Gym.
- Use `.venv\Scripts\python.exe` from `network\`, or `uv run --inexact --extra torch` (uv in the session scratchpad
  as `uvenv`).

## Steps

1. **Check the inputs.** The Champions Gym version installed (`pyproject.toml` pin) is the one that took the latest
   sweep's pools; `assets/sets/builds_md.json.gz` holds the sweep's merged records. Say which sweep and which release.
2. **Rebuild the rows** (every key changes after a sweep, a Champions Gym release, a new builds file or a new live
   scorer, so all battles are rebuilt):
   `cd network; ..\.venv\Scripts\python.exe live_rows.py --workers 12`
   12 processes rebuilt 503 battles in 137 s on 9 Dec 2026; one process takes about an hour. It prints the battles,
   the rows, the rows left out and why, and the live scorer's top-1 on them. Any `error` line: read it before going
   on (a battle the replay cannot follow is reported and skipped, not trained on).
3. **Fine-tune** (the 11 Dec recipe, every setting as in `network/runs/live/ladder-trained-00600-live-all-3ep.json`):
   `..\.venv\Scripts\python.exe -u finetune_live.py --start ..\assets\models\ladder-trained-00600.pt --max-epochs 3 --target 1.0 --keep-last --lr 5e-3 --smooth 0.05 --train query --batch 64 --seed 7 --name ladder-trained-00600-live-all-3ep-<MMDD>`
   - `--target 1.0` so it never stops early, `--keep-last` so epoch 3 is kept (without it the tool keeps the epoch
     of best training top-1, which was epoch 2 on 11 Dec). No `--holdout`.
   - `--name` with the day, so the 11 Dec file is never overwritten.
   - It took 16 s on the GPU on 11 Dec (4,535 rows). When the GPU is not allowed, add `--device cpu`: three epochs
     of a few thousand rows is small enough.
   - `--workers 12` is the default and finds the rows already built. It writes `assets/models/<name>.pt` and
     `network/runs/live/<name>.json`.
   - Check the JSON's `settings` against the 11 Dec file's: `start`, `max_epochs` 3, `lr` 0.005, `smooth` 0.05,
     `train` query, `batch` 64, `seed` 7, `holdout` 0.0, `keep_last` true must all match.
4. **Report to the owner** from the JSON: battles and rows used and left out (by reason), top-1, top-3, the mean
   odds of what they did and the log-loss before and after (on the training rows: there is no hold-out), beside the
   11 Dec model's (top-1 49.5% to 50.6%, top-3 84.7% to 85.1%, log-loss 1.69 to 1.31), `value_moved`
   and `matrix_moved` (both must be 0.0 with `--train query`), `policy_top_flips` and `policy_top2_flips`, the
   seconds. Compare with the previous model's JSON. Top-1 is on the training rows.
5. **Switch live play, only on the owner's word**, between battles with no run going:
   - `config/agent.yaml`: `cg.player_args.scorer_args.checkpoint` to the new file, with a dated comment.
   - `tests/cg/test_startup.py`: the checkpoint name it pins.
   - `python tools/config_reference.py` (regenerates `docs/configuration.md`).
   - `network/README.md`: a paragraph for this tune (rows, battles, before and after, epochs, ended).
   - `uv run --inexact --extra torch poe check` and `cd network; pytest -q`, with no live run.
   - Commit the model, the config, the test, the docs and the README to main with the last commit's git identity,
     the numbers in the message; push. Then start the run only if the owner asked for it.
   Switching changes the live scorer, which is part of every row's key: the next tune rebuilds all rows again.

## Lessons

- 7 Dec 2026, first tune (2,286 rows): at `--lr 3e-4` the query head barely moved (53.8% after 40 epochs); 3e-3
  reached 89.7% at epoch 207.
- 9 Dec 2026, third tune (3,363 rows from 503 battles, 483 with rows): 49.7% → 82.0% top-1, odds 0.44 → 0.66,
  value and matrix unmoved, policy top flips 13%. It hit the 200-epoch cap at epoch 192, still rising: the cap is now
  300. Switches are rows like moves (the label is the Pokémon they switched to; 764 of 4,535 rows on 11 Dec). "Their
  active did not act" (385 then, 497 on 11 Dec) means it got no choice: it fainted first, flinched, slept, or our
  Roar, Dragon Tail, Red Card or an Eject item moved it.
- 9 Dec 2026: the whole row cache was invalid after Champions Gym 0.9.0.dev17 and the sweep; the one-process rebuild
  would have taken about an hour. The parallel rebuild (now `--workers`) took 137 s.
- 11 Dec 2026, held out: the 9 Dec network (82% top-1 on its rows) named 37.9% of 168 later battles, the base 48.7%.
  With `--holdout 0.2` and `--lr 5e-3` the held-out loss was lowest at epoch 3 (top-1 50.3%, top-3 83.9%, log-loss
  1.34; base 49.4%, 82.5%, 1.73), and fell back after; training is fast and seeded (seed 7: a rerun is identical).
  A 3e-3 run toward 90% and a 1e-3 run toward 95% were stopped for this.
- 11 Dec 2026, what went live: the owner chose 3 epochs at 5e-3 on all live rows, the last epoch kept
  (`--max-epochs 3 --target 1.0 --keep-last`; without `--keep-last` the tool keeps the best training top-1, which
  was epoch 2). The held-out runs showed the held-out loss best at epoch 3, which is what sets the epoch count.

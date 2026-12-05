---
name: builds-sweep
description: After a day of ladder play, turn every opposing Pokémon pcsa met into full, plausible, coherent builds and team sets, fill species gaps, audit the builds the player believed live, and regenerate the player's builds file, training's team sets and Champions Gym's pool proposal. Use when the owner asks for the builds sweep, after each day of play, or when asked to update builds or team sets from recent games.
---

# Builds sweep

Run this after every day of play, and whenever the owner asks. It is repeatable: each run adds the new battles and
can revisit old records. **Improve it every run**: write what went wrong and what worked under "Lessons" at the
bottom, and change the steps when a lesson says to.

## What the owner wants (5 Dec 2026)

- Every opposing Pokémon of every Reg M-D battle gets a **FULL** build (4 moves, item, ability, nature, points),
  **plausible and coherent**, starting from the **end of the battle**, where most is known: everything the battle
  confirmed is kept, the rest is filled.
- **Data first, agents check**: fill from Champions Gym's worlds and pool and our ladder data, then agents review
  every record against game knowledge and fix incoherent ones. Use championsbattledata.com for informed guesses
  in tricky spots, then Smogon, op.gg or anything reliable.
- **Coherence**, for example: a fast attacker puts 32 in Speed and 32 in SpA when its damaging moves are special,
  with a matching nature. Turn order is evidence: if it outsped our Mega Raichu Y, its build must be faster, even
  if no known build is.
- **Several plausible builds per battle are fine**. They split that battle's one sighting by share (0.6/0.4),
  so a battle never counts as more than one sighting.
- **Gaps**: a species with no build anywhere gets researched builds (Smogon, op.gg, championsbattledata.com), else
  agent-authored ones. They must be plausible, and they're tagged with their source.
- **One canonical store, everything else generated**: builds seen in M-D and builds not seen in M-D stay
  separate and in sync.
  - `assets/sets/builds_md.json`: seen in M-D, one record per Pokémon per battle.
  - `assets/sets/catalog_unseen.json`: web or authored builds for species with no M-D sighting.
  - Nothing downstream is edited by hand.
- **Live builds outweigh the pool**: a brought Pokémon's sighting counts as 5 CG pool sets in the player's builds
  file. A preview member never brought shows nothing of its build, so it is not a sighting; it only completes the
  team sets.
- Builds must be complete at all times: a partial build is "a huge problem".

## Files

| File | What |
|---|---|
| `tools/builds_cards.py extract` | evidence cards per battle: revealed parts, speed facts and bounds, damage, CG's world builds at the last searched decision, agreeing pool or ladder builds → `output/builds_sweep/cards-YYYY-MM-DD.json` |
| `tools/builds_store.py seed / merge / gaps` | the store: data-only first guesses for new records; merge reviewed records (validated: complete, legal, confirmed parts kept, shares sum to 1); list gaps |
| `tools/builds_export.py [--check]` | generates the player's builds file `assets/sets/lookahead_builds.json`, training's `network/trainer/data/seen_teams.json` and `teams.json`, and CG's `exports/cg-pool/YYYY-MM-DD.json` plus `.md` |
| `network/make_build_table.py --data ..\..\poke-champions-gym\data` | training's guessed-build table, after teams.json changes |
| workflow script `builds-sweep-review` | the review agents (below) |

## Steps

Never touch the phone or a live pcsa run while sweeping. The live player loads the builds file only at start, so
the new file reaches play at the next run. Use `uv run --inexact --extra torch` (uv lives in the session
scratchpad as `uvenv`) or `.venv\Scripts\python.exe`.

1. **Extract**: `python tools/builds_cards.py extract --since <first day not yet swept>`. Read the printed summary,
   including the gaps and the battles left out. A battle still in play is skipped.
2. **Seed**: `python tools/builds_store.py seed`. New records only; reviewed records are kept.
3. **Review** with about 8 agents (the Workflow tool; the owner approved agent fan-out for this sweep):
   - 6 reviewers, about 24 battles each. Each writes `output/builds_sweep/reviewed/batch-N.json` for every card of
     its battles, under the build rules below. Each also reports where CG's live belief (the world builds) was
     clearly wrong in a way that mattered, which is the live-quality audit.
   - 1 researcher for the gap species, writing `output/builds_sweep/reviewed/catalog.json`.
   - 1 checker, after all of them, which mechanically audits and fixes every reviewed file and reports recurring
     mistakes.
   - The script is `review-workflow.js` next to this file: run it with the Workflow tool (`scriptPath`) and new
     `args`: `{batches: [[battle ids]...], gaps: [species]}`. The battle ids are in `output/builds_sweep/cards-*.json`.
     Improve the script when a lesson calls for it.
4. **Merge**: `python tools/builds_store.py merge output/builds_sweep/reviewed/batch-*.json`. Fix every refused
   record and merge again. Copy the researcher's builds into `assets/sets/catalog_unseen.json` after checking
   them. `python tools/builds_store.py gaps` must list nothing, or only what is explained.
5. **Export**: `python tools/builds_export.py`, then
   `cd network; ..\.venv\Scripts\python.exe make_build_table.py --data ..\..\poke-champions-gym\data`.
6. **Check**: `uv run --inexact --extra torch poe check` (and the network tests: `cd network; pytest -q`).
   Don't run them during a live game; they compete with the search for the CPU.
7. **Gate**: run CG's checker on the export before anything is handed over:
   `$env:PYTHONPATH='..\poke-champions-gym\python'; python ..\poke-champions-gym\tools\pools\check_export.py exports/cg-pool/*.json`
   (from CG 0.9.0.dev11). It exits 1 if any team is rejected (legality, completeness, Item Clause, duplicates) and
   lists coherence warnings. Fix the rejections and the warnings in the store, re-export, and run it again.
8. **Commit and push** to main (git identity from the last commit), with the numbers in the message.
9. **Hand-off to CG**: message the `poke-champions-gym` session that `exports/cg-pool/<days>.json` are committed.
   CG validates them (legality, completeness, coherence warnings, duplicates; tools/pools/check_export.py from
   dev11) and replies with what it accepted and rejected. Fix the rejections in the store, not in the export.
10. **Report to the owner**: battles, records reviewed, alternatives, gaps filled and from where, the live-quality
   findings (where the player believed a wrong build), and the lessons below.

## Build rules (give these to every reviewer)

- Level 50; points at most 32 per stat and 66 in total (CG's regmd-singles); Champions behaviour wins over
  Showdown.
- Confirmed parts (revealed moves, item shown, consumed or held as a Mega stone, ability) are in every build of the
  record, unchanged.
- Speed facts are constraints: moved first → faster than our known speed; moved second → slower. Caveats are
  priority, Trick Room, Choice Scarf, Tailwind, paralysis and stages. If nothing known fits, use the most plausible
  spread that does, and say so.
- Coherent spreads and natures:
  - Special movesets invest SpA; physical movesets invest Atk.
  - No points in an attacking stat no move uses.
  - Choice items and Assault Vest carry no status moves.
  - Trick Room sets use minimum Speed.
  - The 2 leftover points go to HP or a defence.
- Item clause within a team of six.
- Fill order for unrevealed parts: CG's world builds, then pool or ladder builds, then championsbattledata.com,
  then Smogon or op.gg. Fix incoherent data sets; never copy them (CG's pool has some, e.g. a Modest Bellibolt
  with 0 SpA).
- Each build records the source of every part (confirmed, world, pool, ladder, `web:<url>` or authored) and a
  one-line reason.
- Every set must pass `cg.check_teams` on a team of six copies.

## Lessons

- 5 Dec 2026, first run: CG's own pool holds incoherent sets. Reviewers must fix data builds, not copy them.
  The seed export broke the Item Clause on 37 teams (CG rejected them): the export now picks among each member's
  alternatives so the six items differ, and the reviewers must keep a battle's first builds item-distinct. Counting
  unbrought preview members as sightings inflated the pool's most common sets 8× (Primarina): they are
  no sighting now. One Archaludon card held "Bitter Malice", which Archaludon can't learn; it's probably an OCR
  misread, so check odd moves against the battle log.

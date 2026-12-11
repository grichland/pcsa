---
name: builds-sweep
description: After a day of ladder play, turn every opposing Pokémon pcsa met into full, plausible, coherent builds and team sets, fill species gaps, audit the builds the player believed live, and regenerate the derived builds file, training's team sets and Champions Gym's pool proposal (through which play gets its builds). Use when the owner asks for the builds sweep, after each day of play, or when asked to update builds or team sets from recent games.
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
- **Live builds outweigh the pool**: a brought Pokémon's sighting counts as 5 CG pool sets in the derived builds
  file. A preview member never brought shows nothing of its build, so it is not a sighting; it only completes the
  team sets.
- Builds must be complete at all times: a partial build is "a huge problem".

## Files

| File | What |
|---|---|
| `tools/builds_cards.py extract` | evidence cards per battle: revealed parts, speed facts and bounds, damage, CG's world builds at the last searched decision, agreeing pool or ladder builds → `output/builds_sweep/cards-YYYY-MM-DD.json` |
| `tools/builds_store.py seed / merge / gaps` | the store: data-only first guesses for new records; merge reviewed records (validated: complete, legal, confirmed parts kept, shares sum to 1); list gaps |
| `tools/builds_export.py [--check]` | generates the derived builds file `assets/sets/lookahead_builds.json` (training and the replay tools), training's `network/trainer/data/seen_teams.json` and `teams.json`, and CG's `exports/cg-pool/YYYY-MM-DD.json` plus `.md`; runs the team layer first and writes `teams_md.json` and `seen_teams_o.json` (below) |
| `tools/builds_teams.py build / show` (with `tools/builds_teams_battles.py`) | the team layer: `assets/sets/teams_md.json`, one entry per distinct opposing team (see Teams); `show` lists the repeats with their appearances, W/L/F and first and last dates |
| `tools/builds_teams_o.py` | training's section-O export: `network/trainer/data/seen_teams_o.json` (teams with battles, brings and build alternatives per member; no weights) |
| `network/make_build_table.py --data ..\..\cg-publish\data` | training's guessed-build table, after teams.json changes |
| workflow script `builds-sweep-review` | the review agents (below) |

## Steps

Never touch the phone or a live pcsa run while sweeping. Play gets the new builds only through the CG pool export
(step 9), once Champions Gym ships it. Use `uv run --inexact --extra torch` (uv lives in the session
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
     `args`: `{root: "<absolute path of this pcsa checkout>", label: "YYYY-MM-DD-N", today: "YYYY-MM-DD", cards: ["cards-YYYY-MM-DD.json", ...], batches: [[battle
     ids]...], gaps: [species]}`. `gaps` holds only species with no M-D battle; with an empty list no researcher
     runs, and a species met in a battle gets its builds from that battle's reviewer. The battle ids to review are the
     store's unreviewed records (`reviewed_by` null) after `seed`. It writes to
     `output/builds_sweep/reviewed/<label>/`. **Merge only that folder:** an older sweep's files were merged already,
     and merging them again would undo later fixes. Its `catalog.json` is for species never seen in M-D. A species
     that now has M-D battles gets its builds in the store records, not in `catalog_unseen.json`.
     Improve the script when a lesson calls for it.
4. **Merge**: `python tools/builds_store.py merge output/builds_sweep/reviewed/batch-*.json`. Fix every refused
   record and merge again. Copy the researcher's builds into `assets/sets/catalog_unseen.json` after checking
   them. `python tools/builds_store.py gaps` must list nothing, or only what is explained. Then run
   `python tools/builds_store.py conflicts --out <file>` and go through the new records it lists: fix them with one
   more reviewed file in the sweep's folder (`batch-N-fixes.json`) and merge it. A flag stays only where the battle's
   damage or turn order pins another item, and the report says so.
5. **Export**: `python tools/builds_export.py`, then
   `cd network; ..\.venv\Scripts\python.exe make_build_table.py --data ..\..\cg-publish\data`.
6. **Check**: `uv run --inexact --extra torch poe check` (and the network tests: `cd network; pytest -q`).
   Don't run them during a live game; they compete with the search for the CPU.
7. **Gate**: run CG's checker on the export before anything is handed over:
   `$env:PYTHONPATH='..\cg-publish\python'; python ..\cg-publish\tools\pools\check_export.py exports/cg-pool/*.json`
   (from CG 0.9.0.dev11). It exits 1 if any team is rejected (legality, completeness, Item Clause, duplicates) and
   lists coherence warnings. Fix the rejections and the warnings in the store, re-export, and run it again.
8. **Commit and push** to main (git identity from the last commit), with the numbers in the message.
9. **Hand-off to CG**: message the Champions Gym session that `exports/cg-pool/<days>.json` are committed.
   CG validates them (legality, completeness, coherence warnings, duplicates; tools/pools/check_export.py from
   dev11) and replies with what it accepted and rejected. Fix the rejections in the store, not in the export.
10. **Report to the owner**: battles, records reviewed, alternatives, gaps filled and from where, the live-quality
   findings (where the player believed a wrong build), and the lessons below.

## Teams

`assets/sets/teams_md.json` (generated by `tools/builds_teams.py`, run by the export) holds one entry per distinct
opposing team:
- **id**: the six preview species ids, sorted. The same six met again is the same team, unless they contradict:
  a species with two different confirmed items, abilities or Mega forms, more than four confirmed moves, or an
  item confirmed in one battle and ruled out in another (the cards' `items_ruled_out`). A contradicting team gets
  `~2`, `~3`. The preview order is not compared: it differed in every battle of the same six so far, and whether
  the game shows the opponent's party order is not known.
- **battles**: date, run, our team, outcome and its source (battle log, the run's events, the battle_end sent to
  CG, whose `forfeit` is the opponent's, or our rating after against before), our rating before, the members
  they brought in order of appearance, the lead, turns, the items ruled out per species, and the preview order.
  Brought, lead and preview are indexes into `members`, read from the battle's events.
- **members**: the store record of each member in every battle, plus the parts confirmed across them.
- **stats**: appearances, wins, losses, forfeits, first and last date. An opponent's forfeit is an appearance but
  neither a win nor a loss.

No team weights: pcsa sends CG the reviewed teams with the facts, and CG alone decides weights, recency and
sampling, for training and inference (owner, 5 Dec 2026). pcsa never computes or writes a team weight.

A team met more than once pools its members' builds from the battles that brought the member (an unbrought
member's builds are guesses): shares are averaged over those battles, a build holding an item another battle
ruled out is dropped, and only builds that hold every battle's confirmed parts are kept. If none holds them all,
the latest battle's builds are kept and the team's `notes` say so.

The O export (docs/cg-requests-lookahead.md, section O, as agreed with CG) goes to
`network/trainer/data/seen_teams_o.json`: per team its `battles` (battle, date, outcome, our team, rating), its
`brings` (battle, brought, lead) and, per member, the builds with shares and the confirmed parts every build holds.
No weights: those are CG's. Every alternative passes `cg.check_teams`. An alternative whose item no choice of the
teammates' builds leaves free (Item Clause) is dropped and printed.

## Card fields to use (5 Dec 2026)

- **`revealed.mega`, `bounds.forms`:** Mega Evolutions, including those logged without a form. Speed facts from
  the Mega turn on use the Mega form.
- **`speed.facts[].usable` and its caveats:** priority, possible Prankster, Gale Wings or Triage, Grassy Glide in
  terrain, a speed boost the log didn't show, Illusion. Possible Unburden or Stall, and a White Herb reset, also
  void a fact. Bounds come from usable facts only.
- **`illusion`:** on the Zoroark, `{disguised_as, revealed_on_turn}`. On the disguise,
  `{was_disguise_of, brought_itself}`.
- **`items_ruled_out`: `[{item, turn, why}]`.** Conservative; nothing more is ruled out once an item shows, the
  Pokémon Mega Evolves, or an item-moving move touches it. Never give a build an item listed here.
- **`team`: `{mega_used_by, confirmed_items}`,** for the Item Clause and the Mega rule, without re-reading the
  log.
- **`pool_matches`:** each source (pool, ladder, store) keeps its own top five.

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
  no sighting now.
- 5 Dec 2026, Illusion: an "Archaludon" card held Bitter Malice, which Archaludon can't learn. The battle log showed
  "The opposing Zoroark's illusion wore off!": it was Zoroark-Hisui all along, and the real Archaludon never came
  out. When a move doesn't fit the species, read the battle log before calling it an OCR misread.
- 5 Dec 2026, from the checker (384 fixes on the first review). Tell every reviewer:
  - Copy the card's speed bounds into confirmed. Never write our own Pokémon's speed there.
  - Check the battle log for opposing `mega` and `mega_stone` events the card missed (16 Megas were missed).
  - A Choice item means four attacks: drop Trick, Healing Wish and Memento sets copied from data.
  - Use full spreads: 32 in the attacking stat, 32 in Speed or HP, and the leftover 2 in HP or a defence. Data
    spreads with 14 to 30 SpA, or 2 Speed on Jolly, are noise.
  - A setup move (Calm Mind, Bulk Up, Coil, Shell Smash) or three or more attacks of one kind needs points in the
    matching attacking stat.
  - Write sources as `web:<url>`, never a bare `web`.
  - **Mega rule (owner, 5 Dec 2026): a team may carry any number of Mega stones; only one Pokémon Mega Evolves per battle.** A teammate's Mega Evolution does NOT rule out a stone: after it, the others keep their stones but cannot evolve. (The first review wrongly dropped stones on that ground; corrected the same day.) A Pokémon that stayed in without evolving while its team had not yet Mega Evolved makes a stone less likely, not impossible: lower its share, do not drop it.
  - A species with no evidence gets one shared distribution across battles, minus what that battle's Item Clause
    rules out.
  - A reason reused from another battle must not carry that battle's team context.
  - Speed facts can be void: Grassy Glide priority in terrain, Prankster, a Shell Smash boost the card missed,
    Illusion. Check the log before treating a fact as hard.
  - Infer items that would have shown and didn't: no Sitrus Berry at low HP, no Focus Sash on a one-hit KO from
    full.
  - Each parallel agent uses its own scratch subfolder (one batch overwrote another's file).
- 5 Dec 2026, merge: reviewers left the species out of each build and gave partial sources. merge now takes the
  record's species, marks uncited parts `authored`, and accepts `web:<url>`.
- championsbattledata.com: the Pokémon pages show doubles usage. The singles data is at
  `https://championsbattledata.com/api/battle/Singles/<species id>`, which the gap researcher used.
- Running `ruff format tools` reformats unrelated files: format only the files you changed.
- 5 Dec 2026, evening sweep (9 battles):
  - **Damage pins builds.** Calculated with CG's formula (HP = base + points + 75; other stats = (base + points +
    20) times the nature), damage taken and dealt identified Assault Vest Primarina, a 32 HP Mega Lucario Z, a 32
    Atk Gyarados, a 32 HP/32 Def Bold Milotic and a 0-2 HP Mega Salamence. CG's live worlds had all five partly
    wrong. The card extractor could run these calculations itself.
  - **Card bugs.** A damage note's `our_stat` is the base form's even when we Mega Evolved, and a Mega's speed bounds
    are computed from the base form. Use the Mega's stats.
  - **Speed-coverage gaps decided a game.** No world gave Dragapult a Choice Scarf, and it knocked out our Scarf
    Garchomp first. The Emboar case is the same gap.
  - **CG checks.** `cg.check_teams` on six copies needs a gender, and the `regmd-singles` ruleset applies the species
    and Item Clauses. Check one set at a time with no ruleset, and each battle's six with the ruleset.
  - **A battle that never got past team preview** gets only the shared no-evidence builds.
- 9 Dec 2026 sweep (143 battles, 858 records, six reviewers and a checker; 69 checker fixes, none refused at merge):
  - **Final turns are still outside the cards and the store.** Reviewers read the runs' `midturn_message` lines and
    found over 50 parts there (Mega Evolutions, moves, Life Orb recoil, a Tyranitar that only entered on the last
    turn). Their builds hold these parts, but the store's `confirmed` and `brought` come from the cards, and merge
    checks against the store's copy. The card extractor should parse those lines.
  - **Turn order the cards skip.** When our Pokémon chose a non-priority move and fainted before moving, they were
    faster. This decided many records (Choice Scarf Garchomp over our 214-Speed Basculegion). The extractor should
    make speed facts from those turns.
  - **Damage pins spreads and items, and it overrides the style rules.** Uneven spreads that match
    championsbattledata singles (Primarina 32/0/20/14/0/0, Hippowdon 32/0/12/0/22/0) and walls with a setup move on 0
    attacking points (Bold Nasty Plot Gholdengo, Quiver Dance Vivillon) are real. Keep them when the reason cites
    the damage; the checker must not flatten them. Without damage, the full-spread and setup rules stand.
  - **Mechanics the calculations need:** the log's HP percentages are floored; snow gives Ice types 1.5× Defence;
    use our Mega's stats and Tough Claws; Stamina, Multiscale, burn and Last Respects' power change the numbers.
    Our poisoned Zangoose hit as if Toxic Boost were 2×, not 1.5×, in 11 of 12 measurements: to verify against CG.
  - **Evidence the extractor could flag itself:** screens or weather lasting eight turns (Light Clay, Damp Rock),
    sand ending after five (no Smooth Rock), a third of HP back on re-entry (Regenerator), 100% to 1% under a
    knock-out hit (Focus Sash), one move every time it came in (a Choice item).
  - **Card bugs:** our Weak Armor boost counted a turn early; Swift Swim in rain ignored for a Mega Swampert; Ditto's
    order fact after Imposter; a Baton Pass receiver read at +0; a speed fact using our Speed after a drop later the
    same turn; multi-hit damage notes holding only the first hit; Mega bounds from the base form (still).
  - **Shared no-evidence distributions are behind.** `output/builds_sweep/consistency/distributions.json` lacks about
    20 species met since (Toucannon, Hydreigon, Clefable, Chesnaught, Garbodor and others), so two reviewers wrote
    two different "shared" distributions. It also has defensive natures on 32 attacking points (Volcarona, Venusaur,
    Slowking-Galar, Scizor) and no fast class for Blaziken, Rillaboom or Kangaskhan. Refresh it before the next
    sweep and hand every reviewer the one file.
  - **Item Clause among guessed items:** drop a shared build only when a teammate confirmed the item or every build
    of a teammate with battle evidence holds it. Otherwise keep the whole distribution and list another build first.
  - **Stones were dropped again.** `conflicts` listed 19 new records after the merge: 16 without a stone build and 4
    reasons leaning on a teammate's Mega. Twelve got a stone build at a share of 0.05 to 0.10 and four reasons were
    reworded (`batch-7-fixes.json`). Four stay listed because damage or turn order pins another item (Assault Vest
    Tyranitar, Choice Band and Choice Scarf Garchomp, a boosted Dragonite). Tell reviewers: keep a low-share stone
    build unless the damage or the turn order pins the item, and never give a teammate's Mega as the ground. Not
    evolving can also be the right play (Golisopod stayed Bug/Water in front of a Fire type).
  - **Live belief:** 70 cases in 59 battles where CG's worlds were clearly wrong, 32 of them in games we lost. Most
    often the worlds had no bulky class (Impish Garchomp, Bold or Calm Archaludon, Calm Umbreon, Bold or Specs
    Alolan Ninetales, Bold Gholdengo, Assault Vest Primarina), no Choice Scarf Garchomp, and kept items the battle
    had ruled out. The list is in `output/builds_sweep/summary-2026-12-09-1.json`.
  - **Script:** the card files and today's date now come from `args`; no researcher runs without gap species.

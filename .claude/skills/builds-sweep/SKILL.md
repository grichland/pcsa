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
  - `assets/sets/builds_md.json.gz`: seen in M-D, one record per Pokémon per battle.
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
| `network/make_build_table.py --data <CG>\data` | training's guessed-build table, after teams.json changes |
| `tools/builds_autoreview.py` | the automatic review: every brought Pokémon by Champions Gym's own deduction over the battle (its last searched decision replayed with the sweep's distributions as the build table: revealed parts, speed, Choice lock, item tells, Item Clause and damage), the rest from the shared distributions; writes a reviewed file for `merge` and the flagged records for agents; `--compare` measures it against an agents' review |
| workflow script `builds-sweep-review` | the review agents (below) |

## Steps

`<CG>` below is the Champions Gym checkout next to pcsa: `..\cg-publish` in the docs, `..\poke-champions-gym` on
the owner's laptop. Use the one that exists.

Never touch the phone or a live pcsa run while sweeping. Play gets the new builds only through the CG pool export
(step 9), once Champions Gym ships it. Use `uv run --inexact --extra torch` (uv lives in the session
scratchpad as `uvenv`) or `.venv\Scripts\python.exe`.

1. **Extract**: `python tools/builds_cards.py extract --since <first run folder not yet swept>`. `--since` compares
   run folder names (`20261209-0853` works); `--out` is a FOLDER (default `output/builds_sweep`), never a file name.
   It writes one `cards-<run date>.json` per run date and replaces that day's file, so when `--since` starts partway
   through a day, extract that whole day into a scratch folder and copy that day's file in, or the day's earlier,
   already swept battles lose their cards (the team layer reads their items ruled out). After extracting, check that
   every battle in the store still has a card. Read the printed summary, including the gaps and the battles left
   out. A battle still in play is skipped.
2. **Seed**: `python tools/builds_store.py seed`. New records only; reviewed records are kept.
3. **Automatic review** (11 Dec 2026, the owner: "use deduction like CG does"; damage is one fact among the others):
   `python tools/builds_autoreview.py --distributions output/builds_sweep/reviewed/<label>/distributions.json --out output/builds_sweep/reviewed/<label>/auto.json`
   It needs the sweep's distributions (the review workflow's first stage, or the last sweep's file when no species
   changed). About 10 s for 173 battles: 1,031 of 1,038 records settled, 7 flagged (`auto-flagged.json`: Illusion, a
   replay that fails, or no deduced build holding the confirmed parts). Then run the review agents (below) on the
   flagged records' battles only, and merge `auto.json` first and the agents' files after (theirs win on the same
   keys). Until the comparison in the Lessons says the automatic review matches the agents', keep a spot check:
   one reviewer on a sample of about 20 deduced battles, and `--compare` against its file.
4. **Review agents** with about 9 agents (the Workflow tool; the owner approved agent fan-out for this sweep):
   - 1 distributions agent first: it refreshes the shared no-evidence builds per species into
     `reviewed/<label>/distributions.json` (from `output/builds_sweep/consistency/distributions.json`, the store,
     the cards and championsbattledata singles); every reviewer then uses that one file. Pass the last sweep's
     file as `args.prev_distributions` (`output/builds_sweep/reviewed/<last label>/distributions.json`); without it
     the agent starts from the 5 Dec file.
   - 6 to 7 reviewers, about 24 battles each. Each writes `output/builds_sweep/reviewed/batch-N.json` for every card of
     its battles, under the build rules below. Each also reports where CG's live belief (the world builds) was
     clearly wrong in a way that mattered, which is the live-quality audit.
   - 1 researcher for the gap species, writing `output/builds_sweep/reviewed/catalog.json`.
   - 1 checker, after all of them, which mechanically audits and fixes every reviewed file and reports recurring
     mistakes.
   - The script is `review-workflow.js` next to this file: run it with the Workflow tool (`scriptPath`) and new
     `args`: `{root: "<absolute path of this pcsa checkout>", cg: "<absolute path of <CG>>", label: "YYYY-MM-DD-N", today: "YYYY-MM-DD", cards: ["cards-YYYY-MM-DD.json", ...], batches: [[battle
     ids]...], gaps: [species]}`. `gaps` holds only species with no M-D battle; with an empty list no researcher
     runs, and a species met in a battle gets its builds from that battle's reviewer. The battle ids to review are the
     store's unreviewed records (`reviewed_by` null) after `seed`. It writes to
     `output/builds_sweep/reviewed/<label>/`. **Merge only that folder:** an older sweep's files were merged already,
     and merging them again would undo later fixes. Its `catalog.json` is for species never seen in M-D. A species
     that now has M-D battles gets its builds in the store records, not in `catalog_unseen.json`.
     Improve the script when a lesson calls for it.
5. **Merge**: `python tools/builds_store.py merge output/builds_sweep/reviewed/batch-*.json`. Fix every refused
   record and merge again. Copy the researcher's builds into `assets/sets/catalog_unseen.json` after checking
   them. `python tools/builds_store.py gaps` must list nothing, or only what is explained. Then run
   `python tools/builds_store.py conflicts --out <file>` and go through the new records it lists: fix them with one
   more reviewed file in the sweep's folder (`batch-N-fixes.json`) and merge it. A flag stays only where the battle's
   damage or turn order pins another item, and the report says so.

   Then the damage we took: `python tools/builds_damage.py validate --since <first date of the sweep>` prints how
   many automatic records fit their hits, then `python tools/builds_damage.py apply --since <date> --label <label>`
   writes `reviewed/<label>/batch-damage-fixes.json` (known builds of the species first, else a plausible built one)
   and `damage-for-review.json` (records nothing plausible fits); merge the first like the other files (`--dry-run`
   first) and give the second to a reviewer.
6. **Export**: `python tools/builds_export.py`, then
   `cd network; ..\.venv\Scripts\python.exe make_build_table.py --data <CG>\data` (from `network`, so one more
   `..\`: `..\..\poke-champions-gym\data` on the owner's laptop).
7. **Check**: `uv run --inexact --extra torch poe check` (and the network tests: `cd network; pytest -q`).
   Don't run them during a live game; they compete with the search for the CPU.
8. **Gate**: run CG's checker on the export before anything is handed over:
   `.venv\Scripts\python.exe <CG>\tools\pools\check_export.py exports/cg-pool/<this sweep's days>.json` (the
   installed Champions Gym; setting `PYTHONPATH` to the checkout's newer sources breaks it)
   (from CG 0.9.0.dev11). It exits 1 if any team is rejected (legality, completeness, Item Clause, duplicates) and
   lists coherence warnings. Fix the rejections and the warnings in the store, re-export, and run it again.
9. **Commit and push** to main (git identity from the last commit), with the numbers in the message.
10. **Hand-off to CG**: message the Champions Gym session that `exports/cg-pool/<days>.json` are committed.
   CG validates them (legality, completeness, coherence warnings, duplicates; tools/pools/check_export.py from
   dev11) and replies with what it accepted and rejected. Fix the rejections in the store, not in the export.
11. **Report to the owner**: battles, records reviewed, alternatives, gaps filled and from where, the live-quality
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
- 11 Dec 2026 sweep (173 battles from 9 Dec 08:53 to 11 Dec, 1,038 records; seven reviewers):
  - **Calling the skill by name failed** ("Unknown skill") after the repo was recreated: the session's skill list
    was older. Follow this file directly when that happens.
  - **`--out` is a folder.** Given `cards-2026-12-11.json`, extract made a folder of that name with the day files
    inside; nothing was lost. The day files replace each other, so the whole of 9 Dec was re-extracted into a
    scratch folder and copied in (step 1 now says so).
  - **The checkout is `poke-champions-gym` here, not `cg-publish`.** The script takes `args.cg`; the steps say
    `<CG>`.
  - **The 9 Dec lessons are in the script:** the distributions refresh runs before the reviewers, and the reviewers
    get the stone, Item Clause, damage, turn-order and evidence rules.
  - **Automatic review built and used for this sweep** (`tools/builds_autoreview.py`, step 3; the owner stopped the
    agent review partway and chose it): 1,032 of 1,038 records settled in about 10 s, 467 by Champions Gym's
    deduction and 565 from the distributions (no evidence), and 6 flagged. Four of the 6 came from the stopped
    reviewers' files; two (Heatran with Power Gem, Greninja with Weather Ball) got the top shared build with the
    revealed moves put in (`batch-fixes.json`). All 1,038 merged; CG's gate accepted all 216 exported teams with 0
    warnings. No comparison with agents was made: the two partial reviewer files cover about 300 of the records and
    can serve for one with `--compare`.
  - **The replay's last request may hold no worlds** (a forced switch with one choice): the tool steps back up to six
    requests to one CG searched. 46 battles needed it.
  - **The deduction drops Mega stones** much as the agents did on 9 Dec (19 conflicts): the tool now keeps the
    species' likeliest stone build at 0.05 when no deduced build holds a stone, the revealed moves put in. One stays
    (a Greninja whose shown ability no stone build has).
  - **Trick hid an item.** An Indeedee used Trick, gave our Archaludon its Choice Scarf and received our Leftovers;
    the card took the Leftovers as its own. `tools/builds_events.py` now leaves out an item a Pokémon received, and
    what it later shows of it. Older days' cards were not re-extracted.
  - **CG's checker needs the installed release**: with `PYTHONPATH` on the CG checkout's `python` folder, its newer
    sources do not match the installed binary. Run `check_export.py` with the pcsa venv's Python and no `PYTHONPATH`.
- 14 Dec 2026 sweep (368 battles from 11 Dec 22:44 to 14 Dec 09:14, 2,208 records; no review agents):
  - **Automatic review alone:** 2,180 settled in 30 s (1,004 by deduction, 1,176 by rules), 28 flagged and written by
    hand in `batch-fixes.json`: 8 species with no shared distribution (all preview only: Decidueye-Hisui, Vivillon,
    Quaquaval, Chimecho, Malamar, Eelektross, Sinistcha, Slowbro-Galar), 12 with no deduced build holding the
    confirmed parts, 6 replays with no worlds in the last six requests (two battles), 2 Illusion. The 8 species should
    get shared builds in the next distributions file, which only grew by Hawlucha and Sirfetch'd this time
    (championsbattledata singles, both preview only).
  - **Trick hides the item it gives, too.** A Grimmsnarl's card had no item, yet the log reads "Archaludon obtained a
    Choice Band" after its Trick. The extractor should confirm the item a Pokémon gave away by Trick or Switcheroo.
  - **Deduction keeps builds the turn order contradicts:** `conflicts` listed 20 new speed records. Where other builds
    fit, the contradicted ones were dropped and the shares rescaled (`batch-speed-fixes.json`, 8 records; four
    Dragonites and a Scizor lost their only stone build, so they now show `no_stone_despite_data`, pinned by turn
    order). Twelve stay listed because every build conflicts (three Ceruledge, three Clefable, Milotic, Empoleon,
    Espeon, Scolipede, Corviknight, Gholdengo): look at whether their bounds come from the base form of a Mega or
    from a misread turn before the next sweep.
  - **CG has no Black Sludge**: `cg.check_teams` refused it ("unknown item").
  - **Don't rewrite a file through PowerShell's `Get-Content`/`Set-Content`**: it turned "Sirfetch’d" into mojibake.
    Edit with Python and UTF-8, and compare species names with `ascii()`.
  - **The project check fails on an owner's uncommitted `config/agent.yaml`** (the player-line pin and the
    configuration page). Check those two tests with the file stashed, and commit only the sweep's files.
- 18 Dec 2026 sweep (383 battles from 14 Dec 09:14 to 18 Dec 03:00, 2,298 records; no review agents):
  - **Automatic review again:** 2,269 settled, 29 flagged and written by hand (`batch-fixes.json`; two species
    authored from nothing: Cofagrigus, Wigglytuff). `distributions.json` was copied from the 14 Dec sweep.
  - **A fix's source tag must be one of confirmed, world, pool, ladder, `web:<url>` or authored.** merge refused three
    records tagged `shared`.
  - **Don't run a fix script twice.** It rewrites its own `batch-*.json` with only the records still open, so the file
    no longer shows what was merged; the store is the record.
  - **`no_stone_despite_data`: don't copy the species' top stone build into the record.** For a physical record that
    was a special set. Keep the record's own build and add it again holding the stone at a small share (0.05).
  - **CG's checker also warns on plausibility,** after the hard rules pass: a Timid Garchompite Z with Earthquake,
    Fire Fang and Swords Dance; an Assault Vest set with Stealth Rock. Match nature and spread to the moves' side.
    One such Garchomp was fixed in the store after the export, so it reaches CG with the next sweep.
  - **Six speed records conflict in every build** (two Basculegion, Scovillain, Kingambit, Goodra-Hisui, Primarina):
    look at whether a Choice Scarf or a misread turn explains them before the next sweep.
  - **Why it matters:** a rematch with a team already in CG's table was won 51% of 51 times, one not yet in it 32% of
    34 (to 18 Dec). The table ran a week stale before this sweep; sweep daily while a run is live.
- 18 Dec 2026, second sweep (74 battles of 18 Dec, 03:38 to 14:29, 444 records; a distributions agent, three
  reviewers and two checker passes; label `2026-12-18-2`):
  - **Rebuild the distributions, don't copy them.** The file copied since 11 Dec agreed with 75% of the evidence
    cards (whole move sets seen 25 times were absent); the rebuilt one (222 species, 1,646 builds, up to 32 a
    species) agrees with 99.6%, and the automatic review then flagged nothing (444 of 444 settled). The checker
    still found 15 incoherent shared builds (a Speed-lowering nature on 32 Speed points, Adamant on mixed sets, Bold
    on a physical set): fixed by hand in `distributions.json` and in the batch that had copied them. The generator
    needs those guards.
  - **The automatic review is right on items and wrong on spreads.** Against the first reviewer on 62 brought
    records: same first item 87%, same first spread 53%, same first build 32%. So the day's other 51 battles went
    to two more reviewers, each starting from `auto.json` (the script's `start_from`); their first build differed
    from the automatic one on 42 of 73 and 46 of 70 brought records. Nearly all of it is the damage we TAKE, which
    the deduction does not use (Choice Band Dragonite given Weakness Policy, Choice Specs Archaludon given Red Card,
    a 0-SpA Gholdengo given Modest 32 SpA), then a Mega Evolution on the final turn and bulk. Agents for the day's
    battles are worth it while a run is live; the deduction needs that damage before it can stand alone.
  - **A second review run in the same folder:** `skip_distributions`, `batch_offset` and `start_from` in the script's
    `args`. Move the batch files already merged into `merged/` first, or the checker audits them again and a
    re-merge would undo later fixes.
  - **The export hung for ten minutes and would have run for hours:** `item_clause_pick` tried every combination of
    builds, which was fine at 5 builds a record and not at 30. It now keeps each record's best build per item and
    cuts a branch that cannot beat the best found: the whole store in 0.1 s, the same answers on 4,000 random cases.
  - **Old no-evidence records were re-settled** with the new distributions (the 2,956 `auto:rules` records of 9 to
    18 Dec; `refresh-no-evidence.json`, made with `builds_autoreview.py --all --keys`). The store grew to 60 MB and
    `seen_teams_o.json` to 30 MB, and the exports of 9 to 17 Dec changed (unbrought members' builds), so CG was told
    to take those days again. Deduction records were not redone: against the reviewer the new table was no closer
    than the old (same items and spreads, fewer shared move sets).
  - **Speed conflicts "in every build": read the log for Baton Pass before fixing any.** Walls recorded with 0
    Speed points had moved before our 105-Speed Archaludon, and no fact against our Archaludon was impossible, so I
    gave 24 automatic records the nearest spread that fits (`batch-speed-fixes.json`, `batch-speed-fixes-2.json`).
    The checker then found 8 of them were Baton Pass receivers holding +1 to +6 Speed from Scolipede, Espathra or
    Lopunny (three Clefable, Umbreon, Empoleon, Espeon, Scolipede, Corviknight): their bounds are void, and it put
    those builds back. For the rest it swapped the nature before shaving points (no Jolly on 6 Speed points) and
    checked the hits: plain damage contradicted 6 of the 24. Both files were merged again after the checker.
    `conflicts` lists 85 records at the end, all explained: 21 speed (11 Baton Pass receivers, 8 Choice Scarf
    alternatives agents kept, Ditto after Imposter, one tightened bound) and 63 without a stone where damage or turn
    order pins another item (37 of them from the damage fixes below).
  - **Damage we took, applied to the automatic records of 9 to 18 Dec** (now `tools/builds_damage.py`;
    `batch-damage-fixes.json`). Of 2,517 automatic brought records, 1,151 had a hit
    that could be judged: 768 fit, 117 lost the builds a hit contradicts (others fit), 237 had no fitting build and
    got the nearest change to the attacking side that fits every hit (points 0 or 32, nature, or Choice Band,
    Choice Specs, Life Orb or Expert Belt), 29 fit nothing and were left. Hits are skipped when our side changes the
    damage in a way the script does not model (our Multiscale, Focus Sash at 1 HP, resist berries, screens on our
    team, a Mega of ours with an unknown ability, sand or snow). **Checked first against the agents:** the same
    method on the day's automatic records moved the 35 it changed towards the reviewers' builds (attacking side
    0.26 to 0.63 overlap, item 0.81 to 0.87, nature 0.40 to 0.69, spread 0.26 to 0.40) and no measure fell. A
    record's stone build is kept at 0.05 on the new top build unless the damage needs a boosting item: 37 records
    are newly listed without a stone, all holding Choice Band, Choice Specs or Expert Belt. Run `tools/builds_damage.py validate`
    then `apply` in each sweep after the merge, until the deduction uses the damage itself.
  - **Card bug fixed: the side moving second had its speed state read too late,** as its own move started, so after
    what the first move did to it. Weak Armor's +2 after our hit gave three Ceruledge the bounds 94..97; a paralysis
    from our Thunderbolt halved their Speed for a turn it was not halved; our own Speed was read after their Icy
    Wind or Thunder Wave (9 of 25 facts against our Ceruledge were impossible). `CardTracker` now keeps the stages,
    paralysis and tailwind of the turn's first move. 85 facts on 84 cards changed and 31 bounds. Only the cards'
    `speed` sections were replaced, from a re-extract into a scratch folder (a full re-extract would also replace
    every `pool_matches`), then `builds_store.py refresh`.
  - **Two battles were left out on purpose:** battle 17 of run 115801 (the run was stopped in it) and the 14:56
    battle the laptop's crash cut. Each would record a partial bring as the team's bring.
  - **For the extractor, from the reviewers:** add the damage we take (our HP is logged in exact numbers; it pinned
    Expert Belt, Choice Specs and Choice Band and several 0-Atk spreads); make the turn-order facts the cards skip
    (`output/builds_sweep/scratch/checker/order18.py` reads them from the midturn messages: 141 facts in 23
    battles); compare every "used X" message with the log; take move power from CG's table (First Impression is 100).
    Exact HP also comes from recoil on a knock-out, Pain Split and Leech Seed's heal. Contact that triggers nothing
    rules items out (Rough Skin's damage alone: no Rocky Helmet; no switch after our contact move: no Red Card).
  - **Baton Pass fixed in the cards the same evening:** the Pokémon that comes in on a Baton Pass keeps the Speed
    stage passed to it (`CardTracker._state`). 103 facts on 29 cards changed and 19 bounds, the eleven void ones
    among them; speed sections patched and the store refreshed as above. `conflicts` then lists 75 records (11 speed).
  - **Card bugs still open:** Baton-Passed stages of other stats are not carried into the damage notes; our Speed
    ignores an item we received by Trick; Trick still hides the item it gives; a Mega's bounds are in base-form Speed; the
    final turn's moves and Mega Evolutions are not in the store's confirmed parts (15 more this sweep).
  - **To check with CG:** recoil looks floored, not rounded (five readings); Knock Off from a Meowscarada showed no
    Protean message and it kept its Grass type; no Corviknight showed Pressure on entry; Electro Shot's power and
    SpA rise against `moves.json` (three hits fit 144-169 SpA only). CG's "attacks with no investment" warning
    fires on a real singles spread (Gengar 24/0/0/10/0/32, pinned by Pain Split): keep those builds.
  - **Live belief, 37 cases in 74 battles (25 in losses):** the worlds lack whole classes that decided games:
    Choice Band Terrakion, Meowscarada and Dragonite, Choice Specs Archaludon (three times), physical Mega Heatran,
    Choice Scarf Persian-Alola, 32 HP Dragonite and Salamence, bulky Mega Gengar on 24/0/0/10/0/32, Careful Gliscor,
    0-Atk Impish Dondozo, a bulky Trick Room Chandelure. "Generated" world sets were wrong every time, and worlds
    kept items the battle had ruled out (Life Orb after four hits with no recoil, Leftovers, White Herb).
- 22 Dec 2026 sweep (430 battles from 18 Dec 14:30 to 22 Dec 07:45, 2,580 new records; desktop, no review agents;
  label `2026-12-22-1`):
  - **Runs imported from another machine:** first move what can't be used into `output/runs-unused/` (never delete):
    runs with no battle folder, and battles with no `battle_end` (the run was stopped in them or the phone crashed).
    The extractor's "in play" test reads the file time, and copying makes every file new, so an unfinished copied
    battle is taken for one still being played.
  - **No `output/builds_sweep` on the machine:** extracting from the first run folder present (`--since 20261212`)
    rebuilt the cards of the 746 stored battles that still have runs, as well as the new ones. Cards of battles whose
    runs are archived stay missing; the team layer then lacks only their items ruled out.
  - **No earlier distributions file:** the review workflow can run its distributions stage alone (`batches: []`,
    `gaps: []`; the script stops after it). The agent wrote `output/builds_sweep/scratch/distributions/gen.py`
    (store + cards + pool + cached championsbattledata singles, about 10 s) and `audit.py`; rerun them next time
    instead of an agent. It leaves the `auto:rules` records out as sources (they came from the old distributions).
    Result: 228 species, 4,635 builds; the automatic review then settled 2,564 of 2,580 and flagged 16.
  - **Flagged records by hand** (`scratch/fixes/flagged_fix.py`: the species' top three shared builds the battle
    allows, confirmed parts put in), then judgment on each: drop sets incoherent with what the battle showed (Choice
    Specs with Encore, Toxic Orb Jolly on special moves, Bold under a Speed floor), a Curse/Night Shade wall gets a
    bulky spread, Chesto Berry needs Rest. Every merged record needs `reviewed_by`.
  - **A cosmetic form from the screen** ("florgesyellow") is unknown to CG: give its builds the species `Florges`.
  - **Speed conflicts:** 18 new records; 14 lost the builds the turn order contradicts (`scratch/fixes/speed_fix.py`,
    from the conflicts file's text), which put 6 records on `no_stone_despite_data`. Left: Ditto after Imposter, two
    Mega Banette and a Mega Gengar, where the check uses the base form's Speed (the open card bug).
  - **The damage pass did not run:** the old script lived only on the laptop; it is now `tools/builds_damage.py`.
  - CG's gate accepted all 528 teams of 18-22 Dec; the only warnings are the Gengar 24/0/0/10/0/32 spread (kept).
- 26 Dec 2026 sweep (219 battles, 1,314 records: 24 Dec battles 3-4 of run 223749, all of 25 Dec, 26 Dec to 11:57; run
  live, nice priority, no check or tests; label `2026-12-26-1`; no review agents):
  - **The live run's cards land in the day file of the run's name** (`cards-2026-12-25.json` holds battles dated 26 Dec),
    and the extractor skips only the battle in play. A battle that ended with no readable result (`outcome: unknown`,
    battle-88) and one stopped part-way (no `battle.json`, run 162440 battle-3) are still extracted: drop their cards
    from the scratch file before copying the day files in.
  - **Rebuilding the distributions took four steps:** copy `fetch/gen/audit24.py` to `*26.py`, change the label, the
    `generated` date and `range(12,26)` in fetch; run fetch, gen, audit (230 species, 4,731 builds; 6 cosmetic forms 404
    as before). The automatic review then settled 1,300 of 1,314 and flagged 14 (6 Illusion, 6 replays without worlds,
    2 with no build holding the confirmed item); `flagged_fix26.py` plus two judgment edits (a mixed Garchomp Z set
    dropped, a Bold Assault Vest Primarina dropped); no merge refused.
  - **`speed_fix` needs a date cutoff** (the 24 Dec copy still held 18 Dec); it now takes records after the last sweep.
    Do not let it touch a Mega's or Ditto's conflict: the bounds are the base form's (Lucario Z, Starmie) or void after
    Imposter, so I removed those from the file before merging. A record that loses its only stone build gets one back
    at 0.05 (Garchompite Z Jolly 32, whose Speed holds the 149 floor).
  - **`conflicts` ends at 119** (116 before): the three new ones are Ditto, Mega Starmie and Mega Lucario Z, explained above.
  - **The damage pass did not run again** (the 22 Dec lesson); `tools/builds_damage.py` now does it.
  - **CG's gate warns on a pure wall:** Bold Archaludon with Dragon Tail "lowers the only attacking stat"; Impish fixes it.
  - **Don't pipe through `tail`** in PowerShell (`Select-Object -Last`); and set `(Get-Process -Id $PID).PriorityClass='Idle'`
    at the top of each call to keep jobs low priority (the scripts start no worker processes).- 29 Dec 2026 sweep (406 battles from 26 Dec 13:52 to 29 Dec 18:10, 2,436 records; run live, idle priority, no
  review agents; label `2026-12-29-1`):
  - **Three background chains, about 12 minutes in all:** extract the whole of 25 Dec onward into a scratch folder;
    seed, `fetch29/gen29/audit29.py`, automatic review (2,422 settled, 14 flagged); then `flagged_fix29.py`, merge,
    conflicts, `speed_fix29.py`, merge, `builds_damage.py validate` and `apply --since <first new battle id>`, merge,
    conflicts, gaps; then export, `make_build_table.py`, CG's checker.
  - **Cards to drop before copying the day files in:** a battle with no `battle.json` or with `outcome: unknown`, unless
    the store already holds it (10 dropped this time).
  - **The fix scripts read the store with `builds_common.load_store`** (the store is `builds_md.json.gz` now), and
    `speed_fix29.py` skips Ditto and any record with a confirmed Mega or stone by itself.
  - **`fetch` must skip day files that do not exist** (`range(12, 30)` with an exists test).
  - **Damage pass:** 448 records fit, 129 lost contradicted builds, 7 got a constructed build, 13 fit nothing
    (`damage-for-review.json`), 209 records written. `conflicts` ends at 175 (149 before): the 26 new ones are 23
    without a stone (a boosting item or the turn order pins another item) and 4 speed (Mega Clefable, Mega Floette
    twice, Ditto: the base-form bounds bug).
  - CG's gate accepted all 637 teams of 25-29 Dec; the only warnings are the Gengar 24/0/0/10/0/32 spread.
  - **Quality clean after the merge** (owner, 29 Dec: "a full clean of the builds and assumed build logic"), scripts in
    `output/builds_sweep/scratch29/clean/`: `scan.py` (every stored and shared build against its own moves, item and
    nature), `clean29.py <out>` (repairs the store as a reviewed file and the sweep's `distributions.json` in place),
    `damage_review29.py` (hand builds for `damage-for-review.json`, found with `scratch26c/rev.py`'s `search`, called
    with `speed=False` when a bound is open), `item_clause29.py` (re-items the unconfirmed record of each clash).
    Results: 212 Chesto Berry builds without Rest dropped or re-itemed, 38 Mega abilities on base forms, 26 natures or
    spreads against the moves, 9 of 13 damage misfits rebuilt (the other four are calculator limits: an unlogged crit,
    a Battle Bond boost count, a hit before the Mega Evolution), 17 Item Clause records. `conflicts` 177 -> 146, no
    battle breaks the Item Clause. Not faults, leave them: Ditto, pure walls and screen setters with no attacking
    points, Tatsugiri forms' stone, a Choice item with a confirmed Trick or Parting Shot, Seviper's Final Gambit spread.
  - **`check_team.py` needs `--ruleset regmd-singles`.** CG's notes on single builds come from it, not from
    `check_export.py`: run both before the hand-over.

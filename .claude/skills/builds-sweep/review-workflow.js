export const meta = {
  name: 'builds-sweep-review',
  description: 'Review every opposing Pokemon of the Reg M-D battles into full, coherent, plausible builds; fill species gaps; audit coherence',
  phases: [
    { title: 'Distributions', detail: 'one agent refreshes the shared no-evidence distributions every reviewer uses' },
    { title: 'Review', detail: 'six reviewers, ~24 battles each, plus a gap researcher' },
    { title: 'Check', detail: 'one checker audits and fixes coherence across all reviewed files' },
  ],
}

const ROOT = args.root  // absolute path of the pcsa checkout
if (!ROOT) throw new Error('pass args.root: the absolute path of the pcsa checkout')
const CG = args.cg || (ROOT + '\\..\\cg-publish')  // the Champions Gym checkout next to pcsa (args.cg when it lives elsewhere)
const PY = ROOT + '\\.venv\\Scripts\\python.exe'
const OUT = ROOT + '\\output\\builds_sweep\\reviewed\\' + (args.label || 'unlabelled')  // one folder per sweep: an older sweep's batch files must never be merged again
const DIST = OUT + '\\distributions.json'  // this sweep's shared no-evidence distributions (9 Dec lesson: one file for every reviewer)

const RULES = `
BUILD RULES (the owner's; follow exactly):
- Pokemon Champions, Reg M-D singles, level 50. Stat points: at most 32 in any stat and at most 66 in total (CG's reader; check CG's teams reader in ${CG}\\env\\src\\teams.rs if unsure). The game's behaviour wins over Showdown where they differ.
- Start from the END of the battle, where the most is known: every revealed move, item (shown, consumed, or a Mega stone/Mega form), and ability is CONFIRMED and must appear unchanged in every build of that record.
- Speed facts are constraints: if the card says they moved first against our Pokemon at a known speed (no priority/Trick Room/Scarf/Tailwind caveat), the build must be faster (compute with the card's points_by_nature / CG's stat formula); if they moved second, slower. A build that breaks a hard speed fact is wrong. If no known spread fits, use the most plausible spread that does (e.g. max Speed with a + Speed nature, or Choice Scarf) and say why.
- Coherent spreads: attackers put 32 in their attacking stat and 32 in Speed (or HP if slow/bulky) with a matching nature (Timid/Modest for special, Jolly/Adamant for physical); special movesets use SpA, physical use Atk; no points in an attacking stat the moveset does not use; bulky/support sets invest HP and defences with a defensive nature; Trick Room sets use minimum-speed natures. The leftover 2 points go to HP or a defence.
- Moves: four distinct legal moves the species learns in Champions; the moveset should do the job the confirmed parts suggest (e.g. a Choice item means four attacks, no status moves; Assault Vest means no status moves; a setup move implies a matching attacking stat).
- Item clause: within one battle's six, held items must all differ (Mega stones count as items). MEGA RULE (owner): a team may carry any number of Mega stones; only ONE Pokemon Mega Evolves per battle. A teammate having Mega Evolved does NOT rule out a stone (it keeps the stone but cannot evolve). Mega stones still count for the Item Clause (two different stones are fine).
- Unrevealed parts: fill from data first, in this order: the card's world_builds (what Champions Gym believed, weighted), pool_matches (CG pool + our ladder data), then championsbattledata.com usage pages (WebFetch/WebSearch: https://championsbattledata.com), then Smogon/op.gg. Fix incoherent data builds (e.g. a Modest set with 0 SpA) instead of copying them.
- Several plausible builds per record are welcome when the battle cannot separate them (e.g. Choice Scarf vs Focus Sash). Give each a share; shares of one record sum to 1; the most likely first.
- Every build records the source of each part: source = {"moves": "...", "item": "...", "ability": "...", "nature": "...", "points": "..."} with values confirmed | world | pool | ladder | web:<url> | authored, and a one-line reason.
- Unbrought preview members (brought=false) still need builds (they complete the team of six): use the species' most plausible build that fits the team (item clause).
- LESSONS from earlier sweeps (see the skill's Lessons; the checker fixed these 384 times on 5 Dec):
  * confirmed.min_speed/max_speed are the CARD's bounds, never our Pokemon's speed.
  * Read the battle log for opposing "mega"/"mega_stone" events the card missed; a teammate's Mega Evolution does NOT remove a Mega-stone build (many stones, one evolution); a Pokemon that stayed in without evolving while its team had not yet evolved makes a stone less likely: lower its share, do not drop it.
  * Choice item = four attacks (no Trick/Healing Wish/Memento copied from data). Assault Vest = no status moves.
  * Full spreads only (32 attack stat / 32 Speed or HP / 2 leftover in HP or a defence); data spreads like 14-30 SpA or Jolly with 2 Speed are noise. A setup move (Calm Mind, Bulk Up, Coil, Shell Smash) or three or more attacks of one kind needs points in that attacking stat.
  * Speed facts can be void: Grassy Glide priority in Grassy Terrain, Prankster status moves, a boost the card missed, Illusion (Zoroark-Hisui shows as another species; "illusion wore off" in the log). Check the log before treating a fact as hard.
  * Infer items that would have shown and did not: no Sitrus Berry/Leftovers at low HP, no Focus Sash on a one-hit KO from full, no White Herb when a stat drop stayed.
  * A species with no evidence and no world builds gets the same distribution in every battle (minus what that battle's Item Clause rules out).
  * Do not copy another battle's team context into a reason.
  * SPEED COVERAGE (5 Dec, Mega Emboar): when every build a species has (pool, ladder, store) shares one speed class (e.g. all Adamant 0 Spe), check championsbattledata singles and the battle's own turn order for the faster/slower variants players run, and add them with a share; a world set where every build is slow made the live player certain it outsped a Mega Emboar that then OHKO'd it.
  * Sources are web:<url>, never plain web. championsbattledata.com Pokemon pages show doubles; singles data is https://championsbattledata.com/api/battle/Singles/<species id>.
  * (9 Dec) SHARED NO-EVIDENCE BUILDS: a record with no evidence (an unbrought preview member, or brought and showing nothing) takes its species' distribution from ${DIST} unchanged, minus what the battle's Item Clause rules out. Never write your own "shared" distribution.
  * (9 Dec) MEGA STONES: keep a low-share (0.05-0.10) stone build unless the battle's damage or turn order pins another item; never give a teammate's Mega Evolution as the reason to drop a stone. Not evolving can be the right play (Golisopod stayed Bug/Water in front of a Fire type).
  * (9 Dec) ITEM CLAUSE AMONG GUESSES: drop a guessed build for the Item Clause only when a teammate CONFIRMED that item, or every build of a teammate with battle evidence holds it; otherwise keep the distribution and list another build first.
  * (9 Dec) DAMAGE PINS BUILDS and overrides the style rules: compute with CG's formula (HP = base + points + 75; others = (base + points + 20) x nature). Uneven spreads that match championsbattledata singles and walls with a setup move on 0 attacking points are real when the reason cites the damage. Mechanics: log HP percentages are floored; snow gives Ice types 1.5x Defence; use our Mega's stats and abilities (Tough Claws); Stamina, Multiscale, burn and Last Respects' power change the numbers.
  * (9 Dec) TURN ORDER THE CARD SKIPS: when our Pokemon chose a non-priority move and fainted before moving, the opponent was faster: that is a speed fact.
  * (9 Dec) EVIDENCE TO LOOK FOR: screens or weather lasting 8 turns (Light Clay, Damp Rock), sand ending after 5 (no Smooth Rock), a third of HP back on re-entry (Regenerator), 100% to 1% under a knock-out hit (Focus Sash), the same move every time it came in (a Choice item).
  * (7 Dec) The battle log and the card MISS the battle's final turn and any turn where our Pokemon fainted before our next move menu (the log panel was not opened). What the opponent showed there (a Mega Evolution, a move, an item, an ability, weather from an ability) was still read on screen: look in the run's events file, ${ROOT}\output\runs\<run>\events.jsonl, at the "midturn_message" lines between this battle's battle_start and battle_end (the battle_start line carries the battle_id; the card names the run and battle folder). Treat a move, item, Mega or ability named there as CONFIRMED and say so in the reason (source "confirmed"). Example: run 20261207-011651-run battle 7, Charizard: "Charizardite ... is reacting", "The sunlight turned harsh!" (Drought = Charizardite Y), "used Solar Beam!".
  * (18 Dec) MOVE POWER comes from ${ROOT}\\assets\\game\\cg\\moves.json, never from memory: First Impression is 100 in Champions (90 in Showdown).
  * (18 Dec) DAMAGE WE TAKE pins more than damage we deal, and the cards carry none of it: our HP is logged in exact numbers. Compute their hits on us (it gave Expert Belt Dragonite, Choice Specs Archaludon, Choice Band Rillaboom, 0-Atk Mega Metagross, a special Meowscarada). Tells: damage at 4x that is not a multiple of four means a final 1.2x or 1.3x item (Expert Belt, Life Orb); recoil shows the user's HP. Our own side changes the numbers: Primarina's Torrent below a third HP, a burn on our attacker, Protean working once per entry.
  * (18 Dec) When damage pins only the bulk (say 32 HP), do not copy one slow spread into every build: check championsbattledata singles for where the other 32 points go and keep a fast alternative with a share. Cached singles files: ${ROOT}\\output\\builds_sweep\\scratch\\distributions (cbd and r1218 folders); use them before fetching.
  * (18 Dec) A part the record confirms has source "confirmed" on EVERY build, also on builds copied from ${DIST}. When you swap a status move for an attack, re-check the three-attack rule. The leftover 2 points never go to Speed or an unused attacking stat unless a listed singles spread does exactly that.
  * (18 Dec) Compare every "used X" midturn message with the log, not only the final turn's: a move can be missing from the log mid-battle.
  * (18 Dec) merge sorts a record's builds by share, so listing a less likely build first does nothing. Keep six different items possible within each battle's builds instead.
`

const RECORD = `
OUTPUT FILE FORMAT (JSON, UTF-8, no BOM), write it with the Write tool or python:
{"schema": "pcsa-builds-review/1", "batch": <n>, "records": {"<battle_id>/<species_id>": {
  "battle_id": str, "date": "YYYY-MM-DD", "species": "<CG display name, as on the card>", "brought": bool,
  "confirmed": {"moves": [...], "item": str|null, "ability": str|null, "mega": str|null, "min_speed": int|null, "max_speed": int|null},
  "builds": [{"share": float, "item": str, "ability": str, "nature": str, "points": {"hp":..,"atk":..,"def":..,"spa":..,"spd":..,"spe":..},
              "moves": [4 names], "level": 50, "source": {...}, "reason": str}],
  "reviewed_by": "<agent label>", "updated": "<today, YYYY-MM-DD>"}}}
Names: species, items, abilities, natures and moves spelled as CG's pool spells them (display names, e.g. "Focus Sash", "Toxic Debris", "Sludge Wave"). Before writing, validate each build with CG: run
  ${PY} -c "import champions_gym as cg, json, sys; s=json.load(open(sys.argv[1])); print(cg.check_teams(json.dumps([[s]*6])))" <one-set.json>
(or validate all builds of the batch in one python script you write under YOUR OWN scratch subfolder ${ROOT}\\output\\builds_sweep\\scratch\\<your label> — never a folder another agent uses). A set CG refuses is wrong: fix it.
`

const REVIEW_SCHEMA = {
  type: 'object',
  properties: {
    file: { type: 'string' },
    records: { type: 'integer' },
    with_alternatives: { type: 'integer' },
    used_web: { type: 'integer' },
    refused_by_cg_then_fixed: { type: 'integer' },
    gaps: { type: 'array', items: { type: 'string' }, description: 'species with no data build at all that you had to author or research' },
    live_quality: {
      type: 'array',
      description: 'battles where the builds Champions Gym believed during the game (world_builds) were wrong or implausible in a way that likely mattered',
      items: { type: 'object', properties: { battle_id: { type: 'string' }, species: { type: 'string' }, believed: { type: 'string' }, actual_or_likely: { type: 'string' }, impact: { type: 'string' } }, required: ['battle_id', 'species', 'believed', 'actual_or_likely'] },
    },
    lessons: { type: 'array', items: { type: 'string' }, description: 'what the next sweep should do differently' },
  },
  required: ['file', 'records', 'gaps', 'live_quality', 'lessons'],
}

const batches = args.batches
const OFFSET = args.batch_offset || 0  // batch files are numbered from OFFSET + 1 (a second review run in the same sweep folder)
log(`${batches.length} batches, ${batches.reduce((n, b) => n + b.length, 0)} battles`)

phase('Distributions')
const DIST_SCHEMA = {
  type: 'object',
  properties: { file: { type: 'string' }, species: { type: 'integer' }, added: { type: 'array', items: { type: 'string' } }, fixed: { type: 'array', items: { type: 'string' } }, lessons: { type: 'array', items: { type: 'string' } } },
  required: ['file', 'species', 'added', 'fixed', 'lessons'],
}
// args.skip_distributions: the sweep's distributions.json exists already (a second review run in the same folder)
const dist = args.skip_distributions ? { file: DIST, skipped: true } : await agent(
`You refresh pcsa's shared no-evidence build distributions before the review of the builds sweep. Do NOT touch the phone, adb, scrcpy or any pcsa run; write only ${DIST} and files in your own scratch folder ${ROOT}\\output\\builds_sweep\\scratch\\distributions. Never edit Champions Gym.
Start from the previous file ${args.prev_distributions || (ROOT + '\\output\\builds_sweep\\consistency\\distributions.json')} (read its "note" for the format and the data order; keep that format). Write the new file to ${DIST} with "generated": "${args.today || ''}".
- Cover every species that appears in the store ${ROOT}\\assets\\sets\\builds_md.json.gz (records keyed "<battle_id>/<species_id>") or in the cards ${JSON.stringify(args.cards || [])} in ${ROOT}\\output\\builds_sweep (cards keyed the same, under "cards"). Read the files with short python filters (${PY}); they are large.
- Refresh "observed" from the store's reviewed records and the cards (items, Megas, abilities, moves, items ruled out), and rebuild "builds" from observed first, then Champions Gym's world builds on the cards, CG's pool, then championsbattledata.com singles (https://championsbattledata.com/api/battle/Singles/<species id>, WebFetch).
- Fix what the 9 Dec sweep found wrong: species missing from the file (Toucannon, Hydreigon, Clefable, Chesnaught, Garbodor and others met since 5 Dec); defensive natures on 32 attacking points (Volcarona, Venusaur, Slowking-Galar, Scizor); no fast class for Blaziken, Rillaboom or Kangaskhan; and add the bulky and Choice Scarf classes the 9 Dec live-quality audit found missing (Impish Garchomp, Bold or Calm Archaludon, Calm Umbreon, Bold or Specs Alolan Ninetales, Bold Gholdengo, Assault Vest Primarina, Choice Scarf Garchomp) at the share the data supports.
${RULES.split('LESSONS from earlier sweeps')[0]}
${RECORD}
Validate every build with cg.check_teams as described. Return the structured summary: file, species (count), added (species new to the file), fixed (species whose builds changed for a reason above), lessons.`,
  { label: 'distributions', phase: 'Distributions', schema: DIST_SCHEMA, model: args.model || 'sonnet' })

// No batches and no gaps: the distributions alone (a sweep settled by the automatic review, 22 Dec 2026)
if (!(args.batches || []).length && !(args.gaps || []).length) return { distributions: dist }

phase('Review')
const reviewers = batches.map((ids, i) => () => agent(
`You review opposing Pokemon builds for pcsa (${ROOT}). Do NOT touch the phone, adb, scrcpy or any pcsa run, and do not edit anything under ${ROOT} except your own output file. Never edit Champions Gym.

Your batch: ${ids.length} battles (batch ${i + 1 + OFFSET}). Battle ids: ${JSON.stringify(ids)}.
Today is ${args.today || 'the date your shell prints'}. Evidence cards: the files ${JSON.stringify(args.cards || ['cards-*.json'])} in ${ROOT}\\output\\builds_sweep ({"cards": {"<battle_id>/<species_id>": card}} or a list — inspect first). The files are large: read only your battles' cards with a short python filter (${PY}). Each card: species, brought, revealed (moves/item/item_how/ability/mega), speed facts and bounds, damage notes, world_builds (builds CG's lookahead believed, with weight), pool_matches. If a card is unclear, the battle's own log is at ${ROOT}\\output\\runs\\<card.run>\\battle-*\\battle_log.txt (find the battle by battle_id.json).
${RULES}
${RECORD}
Write your file to ${OUT}\\batch-${i + 1 + OFFSET}.json (create the folder). Cover EVERY card of your battles (6 per battle).${args.start_from ? `\nA FIRST VERSION of every record of your battles is in ${args.start_from} (same format; the automatic review: Champions Gym's own deduction for the brought Pokemon, the shared distribution for the ones with no evidence). Copy the no-evidence records as they are, apart from a mistake you notice: they already follow the shared-distribution rule. Spend your effort on the brought Pokemon: the automatic review ignores most damage and the turn order the cards skip, so check each against the battle log (damage both ways, turn order, midturn messages) and correct item, nature, spread and moves where the battle pins them. Against a reviewer its first build differed on half of the brought records, mostly in spread or nature.` : ''}
Also, per battle, compare what CG believed (world_builds) with the confirmed facts and your reviewed builds; report the cases where the live belief was clearly wrong or implausible in a way that could have changed a decision (like a Glimmora given Glimmoranite most of the weight when it held a Focus Sash).
Return the structured summary.`,
  { label: `review:batch-${i + 1 + OFFSET}`, phase: 'Review', schema: REVIEW_SCHEMA, model: args.model || 'sonnet' }))

const research = () => agent(
`You fill build GAPS for pcsa: species seen on the Reg M-D ladder for which neither Champions Gym's pool nor pcsa's data has any build. Do NOT touch the phone or any pcsa run; write only your output file. Never edit Champions Gym.
Species: ${JSON.stringify(args.gaps)}. Also check the cards (${ROOT}\\output\\builds_sweep\\cards-*.json) for what each of these revealed in our battles (moves, items, abilities, speed) — those parts are confirmed and the builds must agree.
Research each species' common Pokemon Champions (Reg M-D singles) builds online: championsbattledata.com first (WebFetch/WebSearch), then Smogon, op.gg, Pikalytics or any reliable source. For each species give 1-3 full builds with shares, sourced per field (web:<url>); author only what no source covers, coherently.
${RULES}
Write ${OUT}\\catalog.json as {"schema": "pcsa-catalog-unseen/1", "species": {"<CG display name>": [{"share", "item", "ability", "nature", "points", "moves", "level": 50, "source", "reason"}]}} and validate every set with CG as described:
${RECORD}
Return the structured summary (file, records = number of builds written, gaps = species you could not find anything for, live_quality = [], lessons).`,
  { label: 'research:gaps', phase: 'Review', schema: REVIEW_SCHEMA, model: args.model || 'sonnet' })

// No researcher without gap species: a species with M-D battles gets its builds from its battle's reviewer.
const results = (await parallel(args.gaps && args.gaps.length ? [...reviewers, research] : reviewers)).filter(Boolean)

phase('Check')
const CHECK_SCHEMA = {
  type: 'object',
  properties: {
    files_checked: { type: 'integer' },
    records_checked: { type: 'integer' },
    fixed: { type: 'integer' },
    problems_left: { type: 'array', items: { type: 'string' } },
    patterns: { type: 'array', items: { type: 'string' }, description: 'recurring mistakes, for the skill lessons' },
  },
  required: ['files_checked', 'records_checked', 'fixed', 'problems_left', 'patterns'],
}
const check = await agent(
`You audit the reviewed builds of pcsa's builds sweep for coherence and fix them in place. Files: ${OUT}\\batch-*.json and, if it exists, ${OUT}\\catalog.json. Today is ${args.today || 'the date your shell prints'}. Do not touch the phone or any pcsa run; edit only those files. Never edit Champions Gym.
Write a python script (under ${ROOT}\\output\\builds_sweep\\scratch\\checker; the 18 Dec audit's scripts are there and can be reused: check18.py the main audit, dist18.py no-evidence records against distributions.json, order18.py turn order from the midturn messages, verify18.py damage) that checks EVERY record mechanically, then fix what it finds, then re-run until clean:
- schema as below; 4 distinct moves; shares sum to 1 (+-0.01); points each <=32, total <=66 and >=60 unless a reason says otherwise;
- confirmed moves/item/ability present in every build of the record; speed bounds respected (compute Speed with CG's formula: ${PY} -c "import champions_gym as cg; help(cg)" to find a stat helper, or src\\pcsa\\network\\evidence.py stat_from_points);
- nature/spread/moveset coherence (special moves with SpA investment and a SpA or neutral-SpA nature, physical with Atk, no points in an unused attacking stat, Choice/Assault Vest with no status moves);
- item clause within each battle's six (first builds); every set accepted by cg.check_teams on [set]*6;
- the same species should not get wildly different builds across battles without evidence: flag and harmonise unless confirmed parts force the difference.
${RULES}
${RECORD}
Return the structured summary.`,
  { label: 'check:coherence', phase: 'Check', schema: CHECK_SCHEMA, model: args.model || 'sonnet' })

return { distributions: dist, reviews: results, check }
# Requests to Champions Gym: lookahead's guesses and its scoring (3 Dec 2026)

A record of the requests as they were made, 3 to 7 Dec 2026: the Champions Gym versions, settings and network
names in each section are those of its day ("pcsa-modeling" is the training code now in `network/`). What pcsa
plays today is in `config/agent.yaml`.

From the pcsa session, for the Champions Gym session, on the owner's word. Read against CG 0.9.0.dev2 (README,
`env/src/lookahead.rs`, `contracts/LIVE.md` and `MODEL.md`, commit 3d657cf); pcsa itself ran the 0.9.0.dev1
wheel then. Sections E to H follow A to D of `docs/cg-requests.md`. Nothing here was built on either side when it was sent; the status below says what has been since.

**Status, 4 Dec 2026, Champions Gym 0.9.0.dev4 (pcsa now pins it).** Built in CG, from E: the checks of speed
(1), Leftovers, Life Orb and Rocky Helmet (3), entry announcements (4) and Choice lock (6), each on by default
(`checks=0` turns them all off) because none excluded the true build in simulation; a fact that would leave a
Pokémon no build is dropped and named (`dropped`); pcsa's proposed repair is `speedfix`, the nearest nature and
Speed points when no known build fits the speed facts (`repaired`; the world's id then ends in `-s` and four hex
digits). Facts are recorded only until the battle's first gap, unread row or anomaly. From H: the scorer at one
turn (`contracts/SCORER.md` 0.3): one call per decision for every world's root and leaves, values and the
opponent's odds, the 0.8 blend, CG sending each world's 15 earlier requests, replacements inside a line played
on, and `answered_by` on every reply. pcsa plays with it: `config/agent.yaml` names `pcsa.network.scorer:Scorer`, with
pcsa's bring rates (`brings=`) and, since 4 Dec, no `builds=` file: their builds are CG's shipped pool.
Still open: E's damage checks (2 and 5; damage they take stays logged only), Black Sludge in E 3, a scorer that
searches more than one turn (H's depth d; leaves' odds are not used), and the odds each world gave to the action they then took
(decision 6): CG gives each world's `odds` and `opp_actions`, and the match against the next turn's events is
left to the reader of the records.

**Status, 3 Dec 2026, Champions Gym 0.9.0.dev3.** Built in CG: F and G (at least one world per possible three, weighted by an optional bring rates file; worlds drawn from the battle's key, so they stay the same through a battle and after a restart; each searched reply carries `notes.search`), optional rule masks on lookahead (`rules=1`) and two team preview options (`onemega`, `lead`). Next in CG: the checks of E, each switched on only once the true build is deleted zero times in simulation, then the scorer of H at depth 1. The owner confirmed two limits on "delete on contradiction": damage they take is logged, not used to delete, and a fact that would delete every candidate of a Pokémon is dropped and reported. Differences from this request: the count in the notes is `world_count`; there is no list of worlds deleted this turn (a world's id changes when a reveal replaces one of its builds, and `reasons` says what excluded the earlier ones); the opponent in the search switches only to members that have entered unless `unseen=1`, which cost 3 to 4 points with the built-in worst-replies rule and is meant for the scorer. Built in pcsa: the builds and bring rates files (`tools/lookahead_files.py`), the options in `config/agent.yaml`, and the dashboard's readers for `notes.search` (`run/watch_search.py`).

Three kinds of statement are kept apart below: **the owner decided** (asked one choice at a time on 3 Dec),
**pcsa proposes** (mine, open to a better design from CG), and **today** (what the CG source does now, checked
by reading it).

## Where this comes from

pcsa is to play with pcsa-modeling's network (`runs/phase-b-w16`). That network assumes perfect information:
every decision is filled with a guess of the opponent's three and their builds. `lookahead@worlds=N` already
plays that way with an engine search, so the owner decided to improve lookahead and have the network play
through it. The owner's words on 3 Dec, in the pcsa session:

- "champions gym using lookahead player is really similar to what we are trying to do right?"
- "this is an opportunity to have the lookahead fix some things that it should be considering, especially the
  speed, and ev estimating, the leftovers, life orb is probably just the tip of the iceberg"
- "it is also an opportunity to allow for a method to be passed that replaces the reward function it uses by
  default"

## What the owner decided

1. **The evidence lives in Champions Gym.** CG checks its guesses against what the battle showed. This
   replaces the 2 Dec decision that CG stays free of belief tracking.
2. **Their unseen two: at least one world per possible pair, weighted by bring rates**, not the fixed "lowest
   unseen preview indices".
3. **A contradicted world is deleted** and drawn again only from builds that pass every check. The owner chose
   this over keeping such a world at a small weight.
4. **Their replies inside a world: a blend**, 0.8 of the score by how likely each reply is and 0.2 of the worst
   reply. Without a network there are no likelihoods, so the worst replies stay as today.
5. **The scorer returns a position's value and the opponent's reply odds, both in the first version.**
6. **What they chose to do is recorded, not used.** Each world's odds for the action they then took are
   logged; no weight changes from it yet.
7. **The network plays only through lookahead**, as its scorer. pcsa builds no separate network player.
8. **Team preview stays as it is** (the three with the best worst-case matchup; no worlds at preview).
   Reopened by the owner on 4 Dec: see section I.
9. pcsa-modeling only trains. pcsa writes the adapter that turns its network into the scorer of section H.

## Today

- Builds: with `worlds=N`, N draws of a build for each opposing Pokémon whose build is not given, from the
  builds that agree with what it revealed (moves, item, ability, Mega), weighted by count, under Item Clause.
  The table is a file (`builds=`) or the pool; it is static. `worlds` goes from 1 to 16, default 5.
- Their three: the lead, the others shown, then "the lowest unseen preview indices". The opponent in the search
  does not switch to a Pokémon it has not shown (unless only unshown ones are left to send in). The `shown`
  mask is one for all worlds.
- Worlds are drawn afresh at every decision: the seed comes from the request's random source, the player keeps
  nothing per battle, and a world has no id.
- Combining: each action's score is the plain mean over the worlds (`mean_scores`).
- Scoring: the sum of per-turn rewards (HP, Pokémon standing, +100 or -100 for the result), gains discounted,
  less the strongest next hit. An action's score is the mean over its `replies` worst opponent replies.
- The search is a depth-first recursion; deeper levels keep the `width` best actions and `width` worst replies.
- In a live Session a built-in player's reply carries no notes about its choice (only the anomaly and
  correction counts). `Analysis` holds our actions with their final scores, the number of worlds, and the
  first world's opponent choices, one-turn matrix and State; nothing in the Session returns it.

## E. Check every world against what the battle showed

Today a reveal removes the builds that contradict it. The battle rules out much more without revealing
anything. The checks asked for, most useful first:

1. **Speed.** The order of the two sides' `move` events in a turn, against our known speed, bounds their
   speed: nature, speed points, Choice Scarf.
2. **Damage they deal.** Our stats are known and our `hp` events carry numbers, so each hit bounds their
   attacking stat times item: Life Orb, Choice Band or Specs, heavy attack investment.
3. **End-of-turn and on-hit effects.** Leftovers or Black Sludge recovery, Life Orb recoil, Rocky Helmet: seen
   or not seen at a moment when they would have shown (Leftovers shows only below full HP).
4. **Entry announcements.** Intimidate, weather and terrain abilities, Air Balloon: silence on entry rules
   them out.
5. **Damage they take.** Bounds HP and defence investment, Assault Vest. Weaker: their HP is a percentage.
6. **Choice lock.** Two different moves in one stay: no Choice item.

How they apply:

- **The owner decided (3):** a world that fails a check is deleted, and a new one is drawn in its place from
  the builds that pass every check so far, by sighting count. The new world gets a new id (section G).
- **pcsa proposes: because deletion is final, a check fires only when the log leaves no doubt.** That makes it
  a different thing from pcsa's own turn-order evidence (`src/pcsa/network/evidence.py`, 214 lines, in use
  today for build weights). That file is a soft weight: a build whose speed contradicts an order keeps 5%. It
  is a reference for what to model, not a test to copy:
  - it models the speed stage, paralysis, Tailwind, Choice Scarf and Iron Ball in the speed it compares;
  - it says nothing when the two moves' priorities differ, in Trick Room, for a called move (Sleep Talk,
    Metronome), with Quick Claw, or with one of 16 abilities that change order or speed (its list is partial:
    no weather tracking, no Lagging Tail or Full Incense);
  - a speed tie counts as an even chance there. For an exact check a tie proves nothing, so it stays silent.
- **pcsa proposes: where each check must stay silent.**
  - Speed: all of the above, and a `move` event's `priority` is present only when the row showed it.
  - Damage: a multi-hit move, a hit into Substitute or Protect, a turn with a `gap`, and the full range of the
    damage roll. Critical hits: LIVE has no event for them (rule 17), so until pcsa's request B is taken (the
    game's log has shown "A critical hit!" as its own row since version 1.3.0) a damage check has to allow for
    a critical hit on every hit, which leaves only an upper bound on their attack.
  - Items: Leftovers at full HP, an item already removed or swapped (Knock Off, Trick), Life Orb on a move
    that dealt no damage.
- **pcsa proposes: when no known build passes**, the nearest one has its stat points changed until it passes
  (speed first), before the fixed rule. This is the owner's "ev estimating". Decision 3 says a redraw takes
  only builds that pass; this repair is what happens when there are none, so that a world always exists. The
  owner has not ruled on it.
- **The owner decided (6):** with a scorer (section H), log for each world the odds it gave to the action they
  then took. Nothing is weighed by it yet; pcsa will measure it on recorded games.

What pcsa measured on the old regulation, for the size of the prize: the build table contained the move a
Pokémon later revealed 96% of the time, the top-weighted build only 58% (368 recorded battles, 26 to 30 Nov).

## F. Who they brought

"The lowest unseen preview indices" is one fixed pair. Once their lead is out there are 10 possible pairs
behind it, so by chance that pair is exactly right about 10% of the time, and the search never sees the
opponent switch to anything else.

**The owner decided (2):** at least one world for each possible pair of unseen members, weighted by bring
rates.

**pcsa proposes** the details:

- The pairs are those consistent with who has entered: 10 once the lead is out, 4 once a second Pokémon has
  entered, 1 after the third. A Pokémon that enters deletes the worlds without it, as any contradiction does.
  Decision 8 keeps preview as it is, so no worlds are needed before the lead is known.
- A pair's weight is the product, over their unseen preview members, of the bring rate for those in the pair
  and one minus the rate for those out of it, normalised over the possible pairs. Rates come per species from a
  file the caller names (as `builds=` is; pcsa has live rates); with no file every pair is equal.
- Builds are drawn by sighting count inside each world, so they add no weight of their own. A pair's weight is
  split evenly over that pair's worlds. A redrawn world keeps its pair and its share.
- How many worlds: a count of build draws per pair fits better than a total, since the number of pairs falls
  through a game. Two draws per pair is 20 worlds at the start, above today's limit of 16. If `worlds` stays a
  total, it has to be at least the number of pairs. `worlds=1`, `sets=` and `oracle=1` keep the single fill.
- In the search the opponent may switch to that world's unseen members, so the `shown` mask becomes per world,
  and a world's unseen members take the State slots (and the observation's rows) in a fixed order.
- At our replace request the worlds are those already held. At their forced replacement, each unseen member of
  the world is a legal reply.

pcsa's numbers, old regulation, 380 battles with all three seen, lead known: a three drawn by bring rates held
at least two of their real three 75.2% of the time (equal weights 70.0%) and all three 13.9% (10.0%). So the
gain from weights is small; the gain is in covering every pair.

## G. Worlds that stay through a game, and what a reply carries

1. **Weighted mean.** Each world carries its weight and `mean_scores` uses it.
2. **Worlds that stay (new behaviour).** The player keeps its worlds per battle: made when the lead is known,
   reset at `battle_start`, the same from one decision to the next until a check deletes one. Each has an id.
   A scorer with memory (section H) keeps one history per id.
3. **What each reply carries, for pcsa's dashboard and records.** With lookahead playing today, pcsa's
   dashboard shows the screen, the teams, the field and the log; its matrix, win-chance line and
   opponent-build panels stay empty, because the reply says nothing about the choice. Asked, in the reply's
   notes at every turn and replace request (all of it new output except the final scores):
   - our legal actions with their final scores, and which was chosen;
   - per world: id, weight, their three and the builds; the opponent's choices in that world, the one-turn
     matrix of our actions against them (kept for every world, not only the first), and with a scorer the
     reply odds;
   - with a scorer: the value of the current position (pcsa draws it as the win chance);
   - the worlds deleted this turn, each with the check that deleted it;
   - the time taken and the number of positions asked of the scorer.

## H. A scorer in place of the default reward

**The owner decided (4, 5, 7):** a caller's function that lookahead asks about positions, used instead of the
built-in reward; it returns a value and the opponent's reply odds from the first version; replies are scored by
the 0.8 / 0.2 blend; the network plays only this way.

**pcsa proposes** the interface. Much of it is CG's to shape.

- **What the scorer returns, per position:** the position's value for us, and the odds of each of the
  opponent's actions there, over the 14 actions of contracts/MODEL.md as our seat's observation numbers them.
  pcsa-modeling's network gives both in one pass.
- **Mapping the odds onto the search's choices.** Odds on an action that is not a choice in that world (an
  illegal move, a switch to a Pokémon the world does not hold) are dropped and the rest renormalised; if none
  is left, the choices are equally likely. CG knows best how MODEL.md's move and switch indices map onto the
  engine's choices, Mega variants included; please state that mapping where the scorer is documented.
- **The value replaces the reward.** With a scorer, a line's score is the value at its last position, averaged
  over the outcome draws; the per-turn reward, `share`, `discount` and `onehit` do not apply. The scale is
  declared by the scorer (pcsa's is -1 to +1). The scorer is never asked about a finished game: a win is the
  top of the scale, a loss the bottom, anything else the middle. Where a line ends today because we must send
  in a replacement, the scorer can be asked: the network values replace requests too.
- **Depth.** Depth d means the value is asked after d turns. At every position on the way where the opponent
  chooses, the scorer is asked for the reply odds; our own choice at those positions stays the best action.
- **The blend.** At the root, over all of the opponent's choices: 0.8 x (our action's scores against their
  replies, weighted by the odds) + 0.2 x (its score against their worst reply). Deeper, where today only
  `width` replies are searched: the `width` likeliest replies by the odds, renormalised, and the worst of those
  for the 0.2 part. With a scorer `replies` has no effect. The 0.8 should be an option. Without a scorer
  nothing changes.
- **One call for many positions.** Depth 2 takes 1.9 ms today with one world and 14 ms with five;
  pcsa-modeling's network takes about 3.6 ms for one position on CPU (measured 3 Dec in pcsa's environment),
  so asking one position at a time would dominate. The scorer should get all the positions of a search level,
  over all worlds, in one call. Today's search is a depth-first recursion whose narrowing at each level depends
  on the scores of the level before, so with a scorer the search most likely has to run level by level. The
  default player, without a scorer, stays as it is.
- **What the scorer is given**, per position: our seat's observation arrays filled with that world's builds
  (as `tensors(battle, opp_sets=...)` gives them), the world's id, and the searched decisions from the root to
  that position in the same form. The network reads its last 16 decisions, so it adds the searched steps to
  the real history of that world. When a world is deleted the scorer is told, and drops that history.
- **How it is named:** a player argument, as the neural player names its policy, for example
  `player_args={"scorer": "package.module:attr", "scorer_args": {...}}`.
- **A restart.** pcsa-modeling reported (its S2-11) that `policy.observe` gets no Battles, so a policy cannot
  rebuild the decisions it did not answer. The scorer has the same need: after a restart it must be given the
  earlier decisions of each world again.

## I. Team preview with worlds and the scorer (added 4 Dec 2026)

The owner asked on 4 Dec, after the first live game on 0.9.0.dev4, whether the preview "is exploring all possible
teams like it is supposed to". It does not, and the owner asked for this request.

**Today** (`env/src/lookahead.rs`, `preview`, lines 1546-1605; `bindings/src/scorer.rs` `teampreview` passes the
preview straight to it, so a scorer changes nothing here):

- our side: every three that `onemega` allows (with one Mega stone holder, the 10 threes that hold it);
- their side: each of the six shown on its own. Which three they bring is not considered, and the bring rates
  file (section F) is not read at preview;
- each pairing is `players::matchup` (a damage and speed estimate), not a search and not the scorer; no worlds,
  no builds file;
- choice: the three whose best answer to each of their six is best in the worst case, then on average; the lead
  is the member of that three with the best worst case.

Live: run `20261204-142900-run`, battle 1, the preview answered in 16 ms (Zangoose lead, Swampert, Greninja
against Alolan Ninetales, Rhyperior, Bellibolt, Gyarados, Heatran, Regice). The game gives far more time.

**pcsa proposes:**

- **Their threes as worlds.** Each of their 20 possible threes (their lead unknown: each three with each of its
  members as lead), weighted by the bring rates of section F; per three, builds drawn from the `builds=` table by
  sighting count as in the turn search. With no rates file every three is equal.
- **Our options.** Every three `onemega` allows, with each of its members as lead (30 with one stone holder; 60
  without the option). `lead=` still forces a lead when brought.
- **Each pairing valued by the scorer** when there is one: the value of the position at the start of turn 1 with
  our three and lead against that world's three and lead. Without a scorer, today's `matchup` stays as the
  value. The opening position is the same for every option apart from the two leads and the benches, so all of
  them go to the scorer in one call (section H's batching).
- **The choice: the same blend as the turn search (decision 4).** For each of our options, 0.8 x its values
  weighted by their threes' weights + 0.2 x its value against their worst three. pcsa's own preview search on
  the old regulation (in git history at commit cc3fc97, `src/pcsa/network/preview_search.py`, removed 4 Dec with
  the network player) chose by the mean and found it better than maximin.
- **Time.** A budget option (for example `previewms=`), so the player stays well inside the preview timer; pcsa
  waits for the answer up to its own deadline less the tap reserve.
- **Notes.** The preview reply carries `notes.search` like a turn: our options with their scores, their threes
  with weights, and which was chosen, so pcsa's dashboard and records can show why a three was picked.

## J. A reveal no build has: keep the nearest builds (added 4 Dec 2026)

The owner decided on 4 Dec that lookahead draws their builds from CG's shipped `teams.json` (no `builds=`);
pcsa's sightings are a collection only. The owner asked for this request after watching the games below.

**Today:** a revealed move removes every build without it. When none is left, every world falls back to the
fixed fill: the revealed moves, a placeholder per type and a coverage move, no item, Serious, no points. One move
outside the pool therefore throws away every build at once, however well the rest of them fit.

What it did live (pcsa run `20261204-153645-run`, CG 0.9.0.dev4, `lookahead@worlds=5,blend=0.2,rules=1,onemega=1,
unseen=1`):

- **Battle 2, Mega Charizard Y.** Turns 1 to 7: real Y builds in every world, nearly all with Solar Beam. By turn 8
  it had shown Air Slash, Ancient Power and Heat Wave. None of the pool's 34 Charizard builds has Heat Wave (its
  Fire moves are Flamethrower, Overheat, Fire Blast, Flare Blitz), so all 34 were passed over (`passed_over: 34`,
  `move: 34`) and every world held only the three revealed moves; the placeholders added nothing, Fire and Flying
  being covered. Solar Beam was not in any world on turns 8 to 11 and came back only once it was used (turn 12).
- **Battle 1, Torkoal.** Scorching Sands is in none of the pool's 3 Torkoal builds; from that reveal every world
  held Scorching Sands and Temper Flare, no item.
- Species with no build at all in the pool fall back the same way from the start: Rhyperior (seen at a live
  preview on 4 Dec).

**pcsa proposes:**

- **The owner decided (4 Dec), above everything else in this section: every opposing Pokémon has a complete
  build in every world at every point of the game**: four moves, an item, an ability, a nature and stat points.
  A world playing a partial build is, in the owner's words, a huge problem. The points below are how.
- **The owner decided (4 Dec): a world's build always has four moves**, unless the species really has fewer
  (Ditto). Charizard with three moves and Torkoal with two are not builds anyone plays; a world must never hold
  one. This applies to the fixed fill too: where it is still used, it fills to four moves.
- **The owner's view of what this is for:** a backup for the common case where a player replaces one move of a
  known build with another that does the same job, perhaps stronger or more reliable (Heat Wave for Flamethrower).
  The lasting fix for a build that keeps appearing is to add it to CG's pool once pcsa has collected enough
  sightings of it; the function match covers the games before that.
- **The owner decided (4 Dec): moves are matched by their function, and simply.** A damaging move counts as a move
  of its type: Heat Wave is "a Fire attack", so it stands for Flamethrower, Overheat or Fire Blast. A move that
  deals no damage counts as "a non-damaging move": Encore stands for Will-O-Wisp, Roost or Protect. So a revealed
  move matches a build when the build holds a move of the same function, not only the same move.
- **When a reveal leaves a species no build, keep the builds that match by function** instead of the fixed fill:
  each such build with the revealed move put in place of its move of the same function (Heat Wave in place of the
  build's Fire attack; Solar Beam and the rest stay), weighted by count as today. A build matches only if every
  revealed move finds its own move of that function in it, and it agrees with the revealed item, ability and Mega.
- **Name it in the notes** as `speedfix` repairs are: the world member marked repaired, with the moves swapped, and
  a count in `reasons`, so pcsa's dashboard can show that a build was repaired rather than seen.
- **An option** (for example `movefix 0|1`, on by default like the checks) so it can be measured against the
  fixed fill in simulation, as the checks of E were before they were switched on.
- The same for item and ability reveals, if the pool has a build with everything else matching.

## K. Team preview: more build draws per three of theirs (added 5 Dec 2026)

The owner asked for this after section I went live (CG 0.9.0.dev7). Live, the preview with pcsa's network takes
about 0.35 s for 2,160 positions (36 options × 60 worlds; pcsa run `20261204-191607-run`, network on the CPU,
6 threads), well inside the preview timer.

**Today** (SCORER.md 0.5, section 2.2): `worlds` 2 or more gives max(`worlds`, 20) worlds, so with pcsa's
`worlds=5` each of their 20 threes gets **one** draw of builds, then each member as lead (60 worlds). Every option
is therefore judged against a single guess of each three's builds, and one unlucky draw (a support set where they
bring a sweeper) moves that three's values for every option.

**pcsa proposes:**

- **A preview-only draw count**, for example `previewdraws=N` (default 1, today's behaviour): N independent build
  draws per three, each with each member as lead (60 × N worlds), each draw at 1/N of its three's weight. pcsa
  would start at 3: about 6,500 positions, about 1 s with pcsa's network on the CPU.
- Kept separate from `worlds`, which also sets the turn search's cost: raising `worlds` to get more preview draws
  would slow every turn.
- `previewms` and the notes as today; the notes could say the draws per three.

pcsa side when it exists: one option in `config/agent.yaml`'s player name.

## L. Team preview by playouts within a time limit (added 5 Dec 2026)

The owner asked for team preview to pick our three by **playing out** the allowed threes within a time limit, with
**the network as the playout player** on both sides.

**Today** (sections I and K, CG 0.9.0.dev8): one scorer value per pairing at turn 1 (36 options × 180 worlds with
`previewdraws=3`, about 1.1 s live with pcsa's network on the CPU), no game played out.

**pcsa proposes:**

- **Options and worlds as today:** our threes that `onemega` and `lead=` allow, each with each member as lead; their
  threes with leads as worlds, weighted by bring rates, with `previewdraws` build draws.
- **A playout:** from that pairing's first turn request, a game played to its end by **the scorer's network on both
  sides, as a policy without search**: each side's action drawn from (or the best of) the network's odds, `ours`
  for our side and `odds` for theirs (the 0.4 dict already returns both), one batched scorer call per turn for
  every playout in flight. The result is +1 for a win, −1 for a loss; a playout cut at a turn cap takes the
  network's value of its last position.
- **The time limit:** an option `previewms` (pcsa proposes 25000; the game gives about 90 s at team preview and
  pcsa keeps a margin for its taps) bounding the whole search, including the scorer's time, predicted as
  `budget_ms` is for turns.
- **Spending it where it matters:** successive halving over our options: every option gets playouts against worlds
  drawn by weight; after each round the weaker half is dropped, so the last rounds separate the best few.
- **The choice:** the same blend as the turns over the worlds' weighted results; ties keep the turn-1-value pick of
  section I, which also answers if no playout finished.
- **An option** (for example `previewplayouts=1`; 0 is section I's preview) and notes: playouts per option,
  rounds, options left, time, the result per option.

pcsa's old network preview search (removed 4 Dec, in git history before commit 9349719:
`src/pcsa/network/preview_search.py`, `preview_race.py`) raced options the same way on the GPU and found the mean
over their picks better than the worst case.

pcsa side when it exists: the option in `config/agent.yaml`'s player name and pcsa's wait for the preview answer
raised to `previewms` plus a margin.

## M. Builds seen live weigh more, and the worlds follow the counts (added 5 Dec 2026)

The owner: "it is unacceptable that you thought glimmora wouldnt use focus sash when its used more often".

**What happened** (pcsa run `20261205-010648-run`, battle 5; `worlds=16`, CG 0.9.0.dev8, plain shipped pool): their
preview held Glimmora, Regieleki, Grimmsnarl, Skeledirge, Lopunny, Clefable. Counts of Glimmora's items:

| | Focus Sash | Glimmoranite | Air Balloon |
|---|---|---|---|
| CG's shipped pool (sets) | 47 | 31 | 8 |
| pcsa's ladder sightings (all regulations) | 19 | 14 | 2 |
| lookahead's worlds at turn 1, Glimmora led (share of Glimmora's weight) | 28% | 72% | 0% |

It held a Focus Sash (Make It Rain left it at 1%). The pool says about 55% Sash; the worlds said 28%.

**pcsa does now (no CG change needed):** `builds=assets/sets/lookahead_builds.json`, CG's shipped pool plus every
build pcsa saw on the ladder since Reg M-D began, each sighting counted 5 times (`count`, README's builds format);
a sighting with fewer than four moves is completed from the pool set that agrees with it most.
`tools/lookahead_files.py` writes it.
(Later: since CG 0.9.0.dev15 pcsa passes no `builds=` file; play draws builds from CG's pool, which takes pcsa's
`exports/cg-pool/` hand-offs.)

**pcsa asks CG:**

1. **Worlds that follow the counts.** With a few draws per three, the exponential race gives one build per draw,
   so a member's build shares in the worlds can be far from its counts (above: 72% for a 36% item). Could a
   world's weight carry the probability of its builds (importance weights), or the draws per three be stratified
   over the leading builds, so that the share of a build across the worlds matches its count share? At least for
   the item, which decides Focus Sash, Choice and Mega lines.
2. **Notes:** per opposing Pokémon, the item shares across the worlds next to the table's shares, so pcsa's
   dashboard can show the gap.
3. **A separate weight for live builds**, if CG prefers it to pcsa's counts: for example `seen=FILE,seenweight=W`,
   live builds drawn first when they agree with the reveals. pcsa is fine with the counts if CG is.

## N. Dated teams and builds, and a filter to the most recent (added 5 Dec 2026)

The owner: "keep track of builds / full team sets [and the] date of data entry. We need the gym to be able to
filter down to the most recent 500 teams for example."

The ladder moves: what was common a week ago (or under Reg M-C) should stop weighing as much as what is played
now. Today neither CG's pool nor a `builds=` file says when a team or a build was seen, so nothing can be
filtered by age.

**pcsa proposes:**

1. **A date on every team.** In teams.json a team may be an object as well as today's list of six:
   `{"date": "2026-12-05", "source": "pcsa-ladder", "id": "20261205T013408-5104eb96", "team": [six sets]}`.
   A plain list stays valid and counts as undated (oldest). `date` is the day the data was entered (ISO date,
   or date-time); `source` and `id` are free text for where it came from (pcsa's ladder battles carry the
   battle id). CG's shipped pool gets the date each team was added, where CG knows it.
2. **A date on every build in a builds file**, for files given as an object of species: each set may carry
   `dates` (one per sighting, so `count` follows from it) or `first` and `last` with `count`.
3. **A filter to the most recent:** an option on every reader of a pool:
   - `recent=N`: only the N most recent teams (by `date`; ties keep file order; undated teams last). For a
     builds file of sets, the N most recent sightings.
   - `since=YYYY-MM-DD`: only teams or sightings on or after that day.
   - Where: lookahead's build table (`lookahead@recent=500` and with `builds=`), `champions_gym.BatchEnv` and
     the training readers (the pool games are drawn from), and `cg.check_teams` reports the dates it read.
4. **Notes:** the search notes say how many teams or sightings the table was built from and the date range.

**pcsa side:** `network/make_seen_teams.py` writes each ladder team with its battle's date and id, and
`tools/seen_builds.py` keeps one date per sighting, so both files can be filtered once CG reads the dates.
Until then pcsa can write the dated objects only where CG accepts them (a team object would be refused today;
a `date` key inside a set is ignored).

## O. Weighted teams with build alternatives, for training on the teams seen live (added 5 Dec 2026)

The owner plans to have training focus on the teams pcsa meets on the ladder, the most important first. pcsa now
keeps every opposing team it meets:
- `assets/sets/teams_md.json`: one entry per distinct team (the same player's team met again is one entry);
- for each team: the battles it appeared in, which three it brought and which one led, the outcome, and the
  rating;
- for each member: the reviewed builds with shares, and which parts the battle confirmed.

Today a teams file can only give one fixed set per member, and BatchEnv draws teams uniformly (or by
`recent=`/`since=`). Fixing one build per member makes training learn pcsa's guesses as facts. And with about 150
ladder teams against CG's 874, uniform draws can't put the weight where the owner wants it.

**pcsa proposes:**

1. **A team weight.** A team object may carry `"weight": <float >= 0>` (default 1). Every reader that draws teams
   (BatchEnv, DoublesEnv, play_games, neural.evaluate and the training readers) draws in proportion to it, after
   `recent=`/`since=`. **CG decides the weights** (owner, 5 Dec 2026: pcsa sends the pools, CG manages everything for training and inference); pcsa sends the facts per team (battles with date, outcome, our team, rating, brings).
   Weight 0 keeps a team in the file but never draws it.
2. **Build alternatives per member.** In a team object, a member may be a plain set, as today, or
   `{"species": ..., "builds": [{<full set>, "share": f}, ...], "confirmed": {"moves": [...], "item": ..., "ability": ...}}`.
   - Each game draws one build per member in proportion to its shares.
   - The six draws must keep the team's items distinct (Item Clause): redraw, or draw the team's choice jointly.
   - `confirmed` is information only. Every build already holds the confirmed parts, and pcsa's merge checks
     that.
   - CG's checker (`check_teams`, `check_export.py`) validates every alternative.
3. **The opponent's own bring and lead (optional).** A team object may carry `"brought": [[slot, slot, slot], ...]`
   and `"leads": [slot, ...]`: what that team did in each battle pcsa saw. A scripted or snapshot opponent playing
   that team at team preview could bring and lead like the real player in proportion. If this belongs elsewhere
   (F's bring rates), say so.
4. **Reporting what was drawn.** The game's info, or the episode records training reads, say which team id and
   which build index per member were drawn, so pcsa can measure what training actually saw.
5. **Builds files** (`builds=`): no change. lookahead's table stays as M and N made it.

**Agreed with CG (5 Dec 2026):**
- `weight`: the file's weights apply when no `team_weights=` is given; an explicit `team_weights=` replaces them.
  Filters come first; a zero total is an error.
- Shares: CG normalises them per member, and a share of 0 is allowed.
- Each alternative must be the member's species. `confirmed` is checked as a subset of every alternative, and a
  mismatch is an error.
- Item Clause: CG draws the six jointly, weighting each distinct-item combination by the product of its shares,
  with draws from the episode seed. A team with no distinct-item combination is rejected.
- Bring and lead: `"brings": [{"battle": id, "brought": [slots], "lead": slot|null}]`, with slots 0-5 in member
  order. A new `picker="observed"` uses them, falling back to the given picker.
- Reporting: `team_builds()` gives [games, 2, 6] (-1 for a plain set), and `team_ids_str()` gives the team ids.
- lookahead's table comes from `builds=` only. O's alternatives would count the same battles twice.

**pcsa side:**
- `tools/builds_export.py` writes the team file in this format: alternatives, confirmed parts, brings, and per
  battle its date, outcome, our team and rating. No weights: those are CG's.
- Until CG reads it, pcsa also keeps writing the flat file (one build per member).
- How training weights teams is CG's decision.

## P. Their three holds one Mega Stone holder, as ours does (added 7 Dec 2026)

The owner asked on 7 Dec for the opponent's guessed threes to follow the rule ours do with `onemega=1`.

**Today** (CG 0.9.0.dev13): our options at team preview are the threes with exactly one Mega Stone holder (36 of 60
for a team with two holders). Their threes are all 20, each with each lead, weighted by bring rates, with builds
drawn per member; a three's builds may hold zero, one or several stones, and one of them Mega Evolves per battle.
In a battle, at least one world is kept for every possible pair behind their lead.

**The owner asks:** their worlds, at team preview and in the turn search, restricted to threes whose drawn builds
hold exactly one Mega Stone holder, when their six can make such a three.

**pcsa's counts** (assets/sets/builds_md.json at 4623343: 153 Reg M-D battles, 121 with all three of theirs seen;
a holder is a member whose highest-share reviewed build carries a Mega Stone):

| Stone holders in their brought three | Battles | Share |
|---|---|---|
| 0 | 18 | 15% |
| 1 | 97 | 80% |
| 2 | 6 | 5% |

Their six held two holders in 89 of 153 battles, one in 29, three in 29, none in 2, four or five in 4. A Mega
Evolution was seen in 95 of 153 battles.

So exactly one holds in four games of five; a hard rule would leave out the real three in the fifth. Whether this
is a mask or a weight is CG's to decide; the owner's wording was a restriction.

## Q. Some of lookahead's own reward blended into the scorer's value (added 7 Dec 2026)

The owner asked on 7 Dec for an option that blends lookahead's calculated damage into the value a line is scored
by.

**Today** (section H, CG 0.9.0.dev14): with a scorer, a line's score is the scorer's value at its last position
and nothing else; the built-in per-turn reward (damage dealt and taken, knockouts, `share`, `discount`, `onehit`)
does not apply. Without a scorer the built-in reward alone scores the line.

**The owner asks:** an option, for example `rewardmix=W` (0, today's behaviour, to 1, the built-in reward alone),
so that a line's score is (1 - W) x the scorer's value + W x the built-in reward of that line, the reward put on the
scorer's scale.

**Why, from pcsa's replays and losses (facts for CG's design):**

- docs/investigations/2026-12-05-bad-choices.md, the Emboar case: on the true builds the built-in reward answers
  switch Garchomp at depths 2, 3 and 4 (depth 4: -1.76 against -7.63 for Shadow Ball), and the scorer sees a near
  tie (about 0.90 against 0.92).
- The network's values crowd together at the ends of its scale (pcsa's soft_clip keeps their order, but lines
  between -0.9 and -1.03 come out about 0.05 apart), so near a lost or won position the scorer barely separates
  a line that deals damage from one that does not.
- docs/investigations/2026-12-06-losses.md: scores of 0.5 to 0.8 while behind on material, and passive choices
  (Recover or Nasty Plot at +4, a switch in place of a guaranteed knockout) where the damage on the board
  favoured attacking.

**Open for CG:** how the reward is scaled onto the scorer's scale (it is unbounded today: -10 to +1.4 in the replay
tables), whether the mix applies at every depth or at the leaves, and how it meets the root blend and the worst
term. The notes could carry both parts per action, so pcsa can see which one decided.

pcsa side when it exists: one option in `config/agent.yaml`'s player name.

**Status, 9 Dec 2026:** built in Champions Gym 0.9.0.dev15 as `rewardmix=W` (0 to 1, default 0.1) with
`rewardscale` (default 11, one full Pokémon): each line end's value is (1 - W) x the scorer's value + W x the
built-in reward put on the scorer's scale by a tanh, mixed once at the line end. pcsa's player name does not set it,
so play runs at the default; to choose it, add `rewardmix=<W>` to `cg.player` in `config/agent.yaml`. The notes carry
both parts per action (`score_scorer`, `score_reward`) when W is above 0.

## Order, and what pcsa does

Most useful first for pcsa: F and G, then E.1, E.3, E.2, then H, then the rest of E.

pcsa will:

- write its live sightings as a `builds=` file and its bring rates as the file of section F;
- write the scorer for pcsa-modeling's network once H's interface is fixed;
- rewrite its dashboard's readers for the notes of G.3;
- score each check on recorded battles before it is switched on (how often a deleted world was in fact wrong,
  and how often the true build survived). The old-regulation battles are in
  `archive\pcsa-output-20261203.zip`; Reg M-D has only the few played since 2 Dec.

## Questions for CG

1. The Battle holds HP as a percentage for both sides, while our `hp` events carry numbers. Should the damage
   checks run on the events as they arrive, or from the percentage?
2. How many positions does a search ask about at depth 2, 3 and 4 with the default width? That sets the batch
   size for H.
3. Is the list in E missing anything the engine can check cheaply?
4. With deletion (decision 3), which of the checks in E would you not trust to be exact from the log?
5. Where this request says "pcsa proposes", is there a simpler design that gives the owner's nine decisions?
6. Section I: is one turn-1 value per pairing enough at preview, or should each pairing be searched a turn deep
   as the turn search is? And how long may a preview answer take inside a live Session?
7. Section J: with moves matched by function (a damaging move by its type, every other move as "non-damaging"),
   should the function match apply only when no build holds the exact move (as proposed), or always? For a
   species with no build at all, how should the fixed fill reach four moves? And how should pcsa hand CG a build
   it has collected enough sightings of, for the pool?

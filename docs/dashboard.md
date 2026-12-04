# The dashboard

`pcsa watch` serves a read-only page about one run on `http://127.0.0.1:8765/`, while the run plays or after it
has ended:

```
uv run pcsa watch                                             # the newest run under output\runs
uv run pcsa watch --run output\runs\<stamp>-run --port 8770   # a given run on another port; --no-browser to not open it
```

The page only reads the run folder, never touches the phone, and listens on this computer only. It is bound to
the run it was started on.

## Left: the frame and the decision

The newest saved phone frame, and under it the neural player's decision matrix. The opponent's actions run across
the top (their revealed moves, one column for a move not yet seen, their switches, each with the probability the
network gives it), our actions down the side, and each cell is shaded and labelled with the score of our action
against theirs. A bar per row shows our policy. A row's score is its cells weighted by their probabilities, which
is how the network ranks our actions; a "for them" total per column shows how each of their actions turns out for
them.

The network scores a move and the same move with Mega Evolution as separate actions of theirs; the page folds them
into one column and shows the Mega share as "They Mega". Two what-if controls recompute the scores on the page
only: "All / Top 5 / 3 / 2 / 1" keeps only their likeliest actions, and "trust in the prediction" reweights their
probabilities at another temperature.

The action played is written large with the win chance (`(v + 1) / 2` from the value, calibrated when
`cg.value_calibration` is on) and the decision time. A
decision made by a fallback shows its reason instead of the matrix. When a choice rule changed the pick, a banner
names the rule and the network's own pick; a searched decision adds the search's figures, a column with the
search's share per action and a switch that redraws the cells with the search's values.

## Right: the run and the battle

- The record, the win rate over the run and over the last ten battles, the rating with one square per battle
  (click one to look at that battle) and the win-chance line of the current battle.
- The two teams with the field conditions between them. HP is a percentage on both sides, as Champions Gym holds
  it.
- The battle log by turn, saved by the run after every visit to the log.

Warnings open from the top bar.

## The network's belief

On an opposing card, an item or ability the battle has not revealed shows the network's top guess dimmed, with
its probability (the top three in the tooltip), and believed moves fill the empty move slots as dashed chips.
Members seen at team preview but not yet in battle show "brought N%", and "lead N%" during the preview. A revealed
fact always replaces the belief. The belief heads predict no nature or stat spread and do not change the
network's scores; read them as a view into the network, not as scouting.

## Champions Gym's lookahead player

The panels show the built-in `lookahead` player's search (`notes.cg.search`). `config/tower.yaml` plays it with the network as its scorer, which changes what the numbers mean (see "With a scorer" below). Without a scorer, as in the way-back player (the previous `depth=4` line with no scorer arguments), there is no network:
- The matrix rows are our searched actions, plus those a rule mask closed (tagged "closed" with the rule). The columns are their replies merged over lookahead's worlds, each a guess of their three and their builds. A cell is the first turn's score against that reply, averaged by world weight; SCORE is the result of the whole search, so a row's cells and its SCORE can differ in sign. These are lookahead's reward sums (Pokémon standing, HP, the result), not win chances.
- "in N%" over a column is the share of world weight whose worlds hold that reply, not a chance they play it. Lookahead gives no reply odds and no value of the position, so there is no win-chance line.
- The opposing cards' dimmed item, ability and moves are the shares of worlds that give them; an unseen member reads "in N% of worlds".
- The Worlds list under the matrix shows each world's weight and three, the builds a reveal or an evidence check has excluded by kind, the worlds of the last search that are gone (their three is no longer possible or their draw is gone) and those whose id changed (redrawn or repaired).
- A row with cells but no SCORE is an action lookahead did not search to its full depth.

### Evidence checks

Champions Gym 0.9.0.dev4 checks lookahead's guessed builds against what the battle showed without a reveal (its README "0.9.0.dev4", `contracts/LIVE.md` "Search notes"), and the page shows what its notes say:
- The Worlds header lists the builds passed over by kind, with the kind's name as the notes give it and a short label: the reveals `move`, `item`, `mega_stone`, `ability`, the `item_clause`, and the evidence checks `choice_lock` (two moves in one stay: no Choice item), `entry` (no announcement on entry), `leftovers`, `life_orb`, `rocky_helmet` (no row where the item would write one) and `speed` (turn order against our speed). A kind the notes add later shows by its name.
- A world member whose nature and Speed points lookahead repaired to fit the turn order seen (`repaired`) is marked "speed fixed", with the nature and Speed points before and after and the stat the points came from. It is lookahead's fix, never a build seen in the builds table, and the opposing card says in how many of its worlds (by weight) the build was repaired.
- A member's `dropped` facts (set aside because no build that agrees with its reveals passed them all, such as `entry:intimidate` or `choice_lock`) are listed on its world chip and its card.
- Worlds are matched between two searches on the `c<three>-d<draw>` part of their id: a grown `-r` is the same world redrawn and a new or changed `-s` suffix the same world repaired, shown beside the world ("redrawn", "repaired again"); only a world whose three or draw is gone is listed as gone.
- CG records no more evidence after a battle's first gap, unread row or Builder anomaly; its notes carry no field saying so, so the page cannot show it.

### With a scorer

When lookahead plays with a scorer (`player_args.scorer`, `pcsa.network.scorer:Scorer`; Champions Gym's `contracts/SCORER.md`), it searches one turn, and the numbers change meaning:
- A cell is the scorer's value after that pair of actions, played on to our next turn: an expected result between a lost game (−1) and a won one (+1). Within a world a move and its Mega variant are weighted by that world's odds of each, then the cell is averaged by world weight over the worlds that hold the reply. SCORE is per world `blend` × the cells weighted by the world's odds of their replies plus (1 − `blend`) × their best reply, then the worlds' weighted mean, on the same scale. Cells are coloured from the middle of the scale.
- The large percentage over a column is their odds of that reply: each world's reply odds (from the network's opponent head at the world's root) times the world's weight, added up, so all their replies add up to 100%; "in N%" under it is still the share of worlds that hold the reply. Replies that do not fit the four move and five switch columns are left out of the page, not of the odds. When no world gives odds above 0 (a replace request, where they do not choose) only "in N%" is shown.
- The win chance (header and the line on the right) is the scorer's value of the position, the worlds' weighted mean of their roots' values, mapped from the scorer's scale: lost 0%, won 100%.
- The header adds a Scorer figure: positions valued, history entries, between positions (our replace requests inside lines), leaves reached through replacements played on, lines capped and games ended in the search, the time to build the positions and the scorer's own time, and the scorer's notes.
- In the Worlds list each world also shows its win chance and its likeliest replies with their odds.
- A search that failed (the scorer raised, or no line could be scored) is answered by max damage, and its `notes.search` says `answered_by: fallback` with a `reason`: the decision says "the search failed" with the reason instead of a matrix (a reply whose search scored nothing keeps its matrix under the same banner). A reply with no search note, or one CG repeated, replayed or gave as a last resort, is not read as failed.
- Only a Champions Gym build older than SCORER.md section 9 answers a searched request with no search note at all; pcsa's start-up refuses such a build (it reports no player_status for lookahead with a scorer), so the page shows no banner for it, while the CG adapter's `search_failure` would still log it as `cg_search_failed`.

Runs whose records carry no battle snapshot (`notes.cg.view`) show their record, rating, log and decisions; the
teams, field and matrix panels say why they are empty.

# Bad choices in the 5 Dec 2026 games: what caused them

Date: 2026-12-05. For the owner and for CG.

Live play is halted. Nothing here touched the phone, edited CG or was committed.
pcsa reports facts. CG designs any fixes.

## How this was checked

- Six cases from two runs, eight decisions in all, were replayed through CG's lookahead player.
- The live games ran on CG dev10. The replays ran on the installed CG dev11.
- Each case was checked by one investigator. A second agent (the skeptic) then tried to refute it with new seeds, deeper searches and extra controls.
- Where the skeptic refuted a finding, this document gives the corrected cause, or says the cause is open.
- "asplayed" means dev11 with the dev10 options (keepswitches, berry, sash and clause off) and the builds file used at play time (bebd4a0). In every case it reproduced the live dev10 scores exactly (difference 0.0).
- "truth" uses the reviewed builds in assets/sets/builds_md.json. "truth-top" uses only the top reviewed build.
- "budget 0" means budget_ms=0: the search is never cut, so it is repeatable.
- Other replay jobs loaded the machine during these runs. Many budget-bound runs (9000 and even 60000 ms) were cut to a shallower depth. Only uncut rows are used below unless marked.

Investigation folders are under `C:\Users\grich\Code\pcsa\output\investigation\2026-12-05\`. Each case lists its own folders.

## Results at a glance

| # | Case | Turn | We chose | Expected | Verified cause | dev11 alone changes it? |
|---|---|---|---|---|---|---|
| 1a | pingpong | 9 | switch Gholdengo | attack | search horizon (depth 3) on close values | No |
| 1b | pingpong | 10 | switch Froslass | attack | search horizon on close values; not data | No |
| 1c | pingpong | 11 | switch Gholdengo | attack | rule mask (maxswitches=3 allowed it) | No (config maxswitches=2 now forces an attack) |
| 2 | dragapult | 5 | Earthquake | switch Gholdengo | worlds/data (no Scarf Dragapult) | No |
| 3 | emboar | 5 | Shadow Ball | switch Garchomp | data plus search (blend, root pruning) | No |
| 4 | skarmory | 4 | switch Golisopod | switch Gholdengo | search (depth 3, blend 0.5) | Not by design |
| 5 | primarina | 2 | Thunderbolt | switch out | no CG defect shown | No |
| 6 | gyarados | 3 | Thunderbolt (no Mega) | Thunderbolt+Mega | seed noise plus depth cut; not data | No |

---

## 1. pingpong: Froslass and Gholdengo against Mega Golisopod

Run 20261205-170015-run, battle-6 (20261205T173318-7eabd8f1). Decision requests seq 9, 10 and 11 are turns 9, 10 and 11 (cg-messages.jsonl rows 31-38, battle_log.txt turns 8-12).

- Turn 9: Mega Froslass, Taunted, against a freshly entered +0 Mega Golisopod. Garchomp had fainted.
- Turn 10: full-HP Gholdengo against Golisopod at +2.
- Turn 11: Froslass against Golisopod at +4.

The run started with `rules=1` and no maxsame or maxswitches, so both were 3. The current config has maxsame=4, maxswitches=2.

**What we chose (dev10, depth 3, no budget cut)**

| Seq | Chosen | Score | Runners-up | Closed |
|---|---|---|---|---|
| 9 | switch Gholdengo | -0.626 | Blizzard -0.745, Thunderbolt -0.763 | Shadow Ball (same_move) |
| 10 | switch Froslass | -0.885 | Shadow Ball -0.943, Make It Rain -0.963 | Recover (wasted_self), Nasty Plot (boost_ko) |
| 11 | switch Gholdengo | -0.884 | Thunderbolt -0.934, Blizzard -0.942, Shadow Ball -0.943 | Nasty Plot (boost_ko) |

**What was right.** The owner expected an attack. That is not established for turns 9 and 10: the answer depends on search depth and seed. At turn 11 every option scored about -0.93, so the game was effectively lost whatever we chose.

### Turn 9 (seq 9)

**Cause: search horizon, open.** The skeptic refuted the first finding ("network values").

- Depth 3 switches with every seed (0-3), on live and as-played options, with or without budget.
- Depth 2 attacks (Shadow Ball) with 3 of 4 seeds.
- A full depth 4 (budget 0) on the live config attacks with 3 of 3 seeds.
- The first sweep's "depth-4" was really depth 3: its record says budget.cut = dropped_level_4.
- Depth 4 still switches with as-played options and with Golisopod truth-top builds.
- Shadow Ball's closure by same_move was not the cause. Opened, it still loses at depth 3.
- Builds were not the cause. The true Golisopod build (Iron Head) widens the switch's lead.

| Variant (scores: Blizzard / Shadow Ball / Thunderbolt / switch) | Answer | Scores |
|---|---|---|
| asplayed, budget 60000 | switch | -0.745 / -0.734 / -0.745 / -0.626 |
| dev11 live config, depth 3 | switch | -0.713 / -0.693 / -0.753 / -0.631 |
| depth 1 | switch | -0.740 / -0.682 / -0.753 / -0.499 |
| depth 2, seed 0 | Shadow Ball | -0.619 / -0.544 / -0.643 / -0.563 |
| depth 2, seed 1 | switch | Shadow Ball -0.569, switch -0.559 |
| depth 4 full, seed 0 | Shadow Ball | Shadow Ball -0.716, switch -0.733 |
| depth 4 full, seed 1 | Shadow Ball | -0.729 vs -0.740 |
| depth 4 full, seed 2 | Shadow Ball | -0.711 vs -0.733 |
| depth 4 full, as-played | switch | switch -0.702, Shadow Ball -0.773 |
| depth 4 full, Golisopod truth-top | switch | switch -0.642, Shadow Ball -0.718 |
| blend 0.8 | switch | -0.587 / -0.568 / -0.742 / -0.383 |
| blend 1.0 | switch | -0.488 / -0.473 / -0.734 / -0.163 |
| worlds 5 / 64 | switch | switch -0.661 / -0.628 |
| Golisopod truth-top | switch | switch -0.513, best other -0.623 |
| scorer off | Shadow Ball | -8.98 / -8.02 / -8.97; switch not scored |

Note on blend 0: it chose Shadow Ball (-0.858) while Blizzard showed -0.775. This is not a reporting bug. Blizzard was pruned at the root (kept = [False, True, True, True]), so its number is a shallower-level score. Scores of non-kept actions are not comparable with kept ones.

### Turn 10 (seq 10)

**Cause: search horizon on close values, open.** The skeptic refuted the first finding ("worlds/data").

- At depth 3, Golisopod's truth builds (Iron Head in every build) flip the answer to Shadow Ball. This holds for seeds 0-3 and worlds 64. The seed 2 margin is only 0.008.
- Iron Head is what causes that flip. The same builds with Drill Run instead switch by a wide margin (-0.711 vs -0.918).
- At a full depth 4, the truth builds switch in 4 of 4 runs.
- The live 21% Iron Head weight was not a data defect. Before turn 11 Golisopod had shown only Swords Dance and Sucker Punch. Sets with both moves carry Iron Head at 17.7% (bebd4a0) and 22.9% (current file). Two other reviewed Golisopods with that pair have Iron Head shares of 0 and 0.35.

| Variant (scores: Make It Rain / Shadow Ball / switch Froslass) | Answer | Scores |
|---|---|---|
| asplayed | switch | -0.963 / -0.943 / -0.885 |
| dev11 live config | switch | -0.963 / -0.947 / -0.867 |
| depth 1 | Shadow Ball | -0.921 / -0.891 / -0.905 |
| depth 2 | switch | -0.937 / -0.906 / -0.822 |
| depth 3 truth | Shadow Ball | -0.937 / -0.866 / -0.898 |
| depth 3 truth-top | Shadow Ball | -0.927 / -0.857 / -0.896 |
| depth 4 full, truth-top, seeds 0 / 1 / 2 | switch | switch -0.900 / -0.900 / -0.899; Shadow Ball -0.910 / -0.923 / -0.923 |
| depth 4 full, truth, seed 0 | switch | switch -0.903, Shadow Ball -0.911 |
| masks open (noboostko=0, nowasted=0) | Nasty Plot | Nasty Plot -0.636, Recover -0.761, switch -0.905 |
| scorer off | Shadow Ball | -10.45 / -9.09 / -10.83 |

Rule-mask fact (not contradicted): boost_ko closed Nasty Plot. The search rates it -0.636, far above the -0.867 of the live answer. Golisopod's likeliest move was Sucker Punch, which fails against a status move.

### Turn 11 (seq 11)

**Cause: rule mask (confirmed).** maxswitches is the only thing that changes the answer.

| Variant | Answer | Scores |
|---|---|---|
| asplayed (maxswitches=3), budget 60000 | switch | Blizzard -0.942, Shadow Ball -0.943, Thunderbolt -0.934, switch -0.884 |
| dev11 live config with maxswitches=3 | switch | -0.934 / -0.935 / -0.932 / -0.874 |
| dev11 depth 3 (maxswitches=2) | Blizzard | about -0.934 / -0.935 / -0.940; switch closed |
| asplayed + Golisopod truth-top | switch | Blizzard -0.935, switch -0.902 |

### dev11

dev11 alone changes none of the three answers. At turn 9, per-target maxsame opens Shadow Ball, but it still loses at depth 3. At turns 10 and 11, dev11 with the old options and files matches dev10 exactly. Turn 11 now attacks only because pcsa's config went to maxswitches=2.

### Evidence

- First investigation: `...\pingpong\` (seq9-all, seq10-all, seq11-all, run_all.sh, extra.py, table.py).
- Skeptic: `...\refute-pingpong\` (probes.py, seq9\, seq10\, probes1-3.log).

---

## 2. dragapult: Choice-locked Garchomp against 27% Dragapult

Run 20261205-170015-run, battle-6 (20261205T173318-7eabd8f1), seq 4, turn 5 (cg-messages rows 16 and 17). Garchomp (Choice Scarf, 231 Spe) was locked into Earthquake. Dragapult was at 27%. Dragapult's Dragon Darts KO'd Garchomp first.

**What we chose.** Earthquake (dev10): EQ +0.040, switch Gholdengo -0.325, switch Froslass -0.355. Depth 3, no cut, nothing closed.

**What was right.** Switch Gholdengo, but only if Dragapult is almost certainly Choice Scarf. Nothing before turn 5 showed that.

**Cause: worlds/data (confirmed).**

- The play-time builds file (bebd4a0) had no Choice Scarf Dragapult (0 of 350 counts).
- The worlds held Life Orb 10, Light Clay 7, Focus Sash 4, Choice Band 3 (of 24). In each, 231-Spe Garchomp outspeeds and EQ KOs.
- Only Scarf worlds flip the answer, and only at a high Scarf share.
- The reviewer's "CB 0.5 / Sash 0.5" is the item mix from seq 7 on, after Dragon Darts was seen. It is not this request.
- No depth, blend, worlds or keepswitches setting flips it on the live builds. No rule mask is involved.

| Variant (EQ / Gholdengo / Froslass) | Answer | Scores |
|---|---|---|
| asplayed, budget 60000 | EQ | 0.040 / -0.325 / -0.355 |
| dev11 live config, depth 3 | EQ | -0.022 / -0.332 / -0.404 |
| dev11 live, seeds 1 / 2 / 3 | EQ | EQ -0.054 / -0.078 / -0.085; Gholdengo about -0.34 |
| depth 4 full | EQ | -0.091 / -0.404 |
| worlds 64 | EQ | -0.029 / -0.336 |
| blend 0 / 0.8 / 1.0 | EQ | EQ -0.279 / 0.150 / 0.277 |
| truth | Gholdengo | -0.322 / -0.255 / -0.431 |
| truth-top | Gholdengo | -0.428 / -0.207 / -0.486 |
| truth, seeds 1 / 2 / 3 | Gholdengo | by 0.075 / 0.111 / 0.105 |
| truth-top, depth 4 | Gholdengo | -0.498 / -0.284 |
| truth, blend 0 | tie | -0.461 / -0.462 |
| scorer off, truth | EQ | -6.327 / -7.892 / -8.703 |

Scarf share needed to flip (dev11 live config unless noted):

| Scarf share | Answer |
|---|---|
| 12.5% (current file 0dfcc8e) | EQ by 0.31 |
| 25% | EQ |
| 50% (seeds 0, 1, 2) | EQ by 0.12 / 0.13 / 0.10 |
| 75% (seeds 0, 1, 2) | EQ, EQ, Gholdengo (margins +0.019 / +0.012 / -0.005) |
| 90% | Gholdengo |
| as-played file, 75% | Gholdengo |

Per world: Scarf/Adamant worlds favour the switch (EQ -0.426, Gholdengo -0.305). Scarf/Jolly worlds still favour EQ (-0.130 vs -0.164).

Extra fact (after this decision): once Dragon Darts outsped 231-Spe Garchomp, CG still kept builds that cannot do that. Seq 5 had 13 Life Orb Jolly worlds. Seqs 7-11 had only Sash and CB worlds, all at most 213 Spe. With no Scarf build in the file, the speed evidence had nothing to land on.

**dev11.** No. dev11 with today's config and files still answers EQ (-0.022 vs -0.332).

**Evidence.** `...\dragapult\b173318-seq4-all\`, `...\dragapult\extra\` (extra.py, worlds.py), `...\dragapult-refute\` (runs.py, runs.log).

---

## 3. emboar: Shadow Ball into a faster Mega Emboar

Run 20261205-174747-run, battle-1 (20261205T174818-1a9038f4), seq 5, turn 5. Gholdengo at 154/194, +2 SpA, Air Balloon gone. Emboar at 48%, not yet Mega. Mega Emboar used Flare Blitz first and OHKO'd Gholdengo. We still won the game.

**What we chose.** Shadow Ball (dev10): 0.932. Make It Rain 0.911, Recover 0.872, Golisopod 0.598, Garchomp 0.555, Nasty Plot 0.503. Depth 3, nothing closed. Garchomp was not kept at the root (rootkeep 3), so it kept its one-turn score.

**What was right.** The owner expected switch Garchomp. On correct data the built-in reward agrees. The scorer sees a near tie (expected value about 0.90 for Shadow Ball against 0.92 for Garchomp, on truth).

**Cause: data plus search (confirmed as mixed; mechanism corrected).**

1. **Data (necessary).** All 24 play-time worlds held a slow Mega Emboar (Spe 97 or 95 against Gholdengo's 106). With those worlds nothing picks Garchomp. The current store (0dfcc8e) and the truth builds are fast (Mega Spe 109-139). The engine then does KO Gholdengo before it moves (checked in all 24 truth worlds).
2. **Search (why Shadow Ball survives on correct data).**
   - At blend 0.5, Shadow Ball wins on the store and on truth at every seed (0-4) and world count tried (5, 12, 24, 48).
   - Root pruning uses one-turn values, which are far below the depth-3 values for every line. Whether Garchomp is kept is random, even on truth (2 of 4 seeds).
   - Kept with rootkeep 6, Garchomp still loses (0.83-0.85 against 0.87-0.90).
   - Garchomp's worst-case term comes from replies with about 1-2% odds (Drain Punch+Mega, Close Combat+Mega). Their values are noisy: 0.76-0.98 for the same build.
   - Blend 0.8 or 1.0 makes it a seed-dependent near tie. There is no clean threshold.
3. **Network values: refuted as a cause.** The first finding said the network prices losing Gholdengo at only 0.05. In fact the one-turn value after the KO is 0.55-0.65. The 0.90 is the depth-3 value two turns later, which is plausible since we won.

| Variant (Shadow Ball / Garchomp) | Answer | Scores |
|---|---|---|
| asplayed | Shadow Ball | 0.932 / 0.555 |
| asplayed + rootkeep 6 | Shadow Ball | 0.932 / 0.891 |
| asplayed + blend 0.8 + rootkeep 6 | Shadow Ball | 0.938 / 0.921 |
| scorer off, asplayed | Recover | Recover 1.437, Shadow Ball 0.900 |
| store, depth 3, seeds 0-4 | Shadow Ball | SB 0.867-0.898; Garchomp not kept (0.50-0.53) |
| store + rootkeep 6, seeds 0 / 1 / 2 | Shadow Ball | 0.867 / 0.831; 0.898 / 0.847; 0.898 / 0.832 |
| store + blend 0.8, seeds 0-4 | Garchomp at seed 0 only | seed 0: 0.894 / 0.899 |
| store + blend 1.0, 4 seeds | Garchomp in 3 | |
| truth, seed 0 | Shadow Ball | 0.875 / 0.847 |
| truth, seeds 1 / 2 / 3 | Shadow Ball | SB 0.886 / 0.881 / 0.878; Garchomp kept only at seed 3 (0.858) |
| truth + rootkeep 6, seeds 0 / 1 / 2 | Shadow Ball | 0.875 / 0.847; 0.886 / 0.848; 0.881 / 0.850 |
| truth + blend 0.8, 4 seeds | Garchomp in 3 | seed 1: SB 0.907 / 0.905 |
| scorer off, truth, depths 2 / 3 / 4 | Garchomp | depth 4: -1.76 vs SB -7.63 |
| scorer off, store, depth 2 | Shadow Ball | -5.565 vs -5.596 |
| scorer off, store, depth 4 | Garchomp | -2.25 vs -5.49 |

**dev11.** No. asplayed on dev11 equals dev10 exactly. The live config on dev11 with the corrected store still answers Shadow Ball. keepswitches=1 adds about 1.5 times the positions here (22641 vs 15148). The first finding's claim that a live dev11 game would search shallower came from machine load and is not established.

**Evidence.** `...\emboar\` (b174818-seq5-all\, combos\), `...\refute-emboar\` (run.py, ew.py, out\).

---

## 4. skarmory: switch to Golisopod instead of Gholdengo

Run 20261205-174747-run, battle-3 (20261205T180103-990397f8), seq 3, turn 4 (cg-messages rows 13 and 14). Garchomp was Scarf-locked into Outrage and confused. Skarmory was at 47%, +2 Def, had shown only Iron Defense. Golisopod came in; Skarmory Roosted. Later Gholdengo KO'd Skarmory with Nasty Plot and two Shadow Balls. Heatran never came in. We lost.

**What we chose.** Switch Golisopod (dev10): 0.342. Switch Gholdengo 0.314, Outrage 0.111. Depth 3, no cut.

**What was right.** Gholdengo is plausible, not clear-cut. Depths 1, 2 and 4 and blends 0.8 and 1.0 favour it, with both the live and the truth-like data.

**Cause: search, depth 3 with blend 0.5 (confirmed; mechanism narrowed).**

- Depth 3 is the only depth that picks Golisopod. Depth 4 was not tested in the first sweep (it was cut to 3); run in full it picks Gholdengo.
- Golisopod's margin at depth 3 (0.001-0.042) is inside world-sampling noise. dev11 seed 1 picks Gholdengo.
- The first finding blamed switch-ins of the unseen third member and keepours=2. These are not needed: with Heatran known as the third member, the pattern is the same, and keepours=11 does not flip it on truth-like data.
- Data changes do not change which depths and blends pick Golisopod.
- The built-in reward (scorer off) shows the same depth-3 pattern with truth-like data, so it is not only the network's values.
- No rule mask is involved.
- There are no reviewed builds for this battle in builds_md.json. "Truth-like" means brings with Heatran at 0.999 and Skarmory's observed set (Body Press, Iron Defense, Roost, Iron Head, Leftovers).

Live builds (Outrage / Golisopod / Gholdengo):

| Variant | Answer | Scores |
|---|---|---|
| asplayed | Golisopod | 0.111 / 0.342 / 0.314 |
| asplayed seeds 0-5 | Golisopod 6 of 6 | margins 0.001 (seed 1) to 0.042 |
| dev11 live config, depth 3, budget 0 | Golisopod | 0.051 / 0.242 / 0.222 |
| dev11 live, seeds 0-5 | Golisopod 5 of 6 | seed 1: Gholdengo 0.240 vs 0.231 |
| depth 1 | Gholdengo | 0.010 / 0.179 / 0.347 |
| depth 2 | Gholdengo | -0.024 / 0.379 / 0.469 |
| depth 4 full | Gholdengo | Golisopod 0.134, Gholdengo 0.150 |
| blend 0.6 | Gholdengo | 0.085 / 0.301 / 0.306 |
| blend 0.8 | Gholdengo | 0.160 / 0.411 / 0.461 |
| unseen=0 | Gholdengo | 0.125 / 0.347 / 0.476 |
| scorer off | Gholdengo | -10.84 / -6.11 / -4.13 |

Truth-like data (Golisopod / Gholdengo):

| Variant | Answer | Scores |
|---|---|---|
| depth 1 | Gholdengo | 0.091 / 0.116 |
| depth 2 | Golisopod (tie) | 0.192 / 0.191 |
| depth 3, seeds 0 / 1 / 2 | Golisopod | 0.004 / -0.011; -0.008 / -0.019; -0.002 / -0.016 |
| depth 4 | Gholdengo | -0.055 / -0.024 |
| blend 0.8 | Gholdengo | 0.104 / 0.131 |
| blend 1.0 | Gholdengo | 0.195 / 0.222 |
| keepswitches=0 | Golisopod | 0.070 / 0.009 |
| keepours=11 | Golisopod | 0.123 / 0.071 |
| scorer off, depth 3 | Golisopod | -7.33 / -7.52 |
| scorer off, depth 2 | Gholdengo | -7.10 / -6.96 |

**dev11.** Not by design. Uncut, dev11 depth 3 still answers Golisopod at seed 0. keepswitches=1 makes this search 4.1 times larger (35,624 positions against 8,785). At 9000 ms it may be cut to depth 1 or 2, which pick Gholdengo. That flip would come from a budget cut or the seed, not from better scoring.

**Evidence.** `...\skarmory\` (seq3-all\, batch\, trace.py, backup.py, decomp.py, pairs.py), `...\skarmory-refute\` (refute.py, runA.log, runB.log).

---

## 5. primarina: Froslass stays in for a second Thunderbolt

Run 20261205-170015-run, battle-1 (20261205T170107-025511aa), seq 1, turn 2 (cg-messages rows 6-8). Mega Froslass at 57/145 against Primarina at 63%. Thunderbolt took Primarina to 24%; a critical Sparkling Aria KO'd Froslass. Garchomp then KO'd Primarina. We won.

**What we chose.** Thunderbolt (dev10): 0.117. Shadow Ball 0.085, Blizzard 0.024, switch Gholdengo -0.163, switch Garchomp -0.414. boost_ko closed Nasty Plot. Depth 3, no cut. The switches were not kept at the root.

**What was right.** Not shown to be anything else. The reviewer implied a switch to Gholdengo. CG prefers staying in robustly, even with Assault Vest Primarina in every world.

**Cause: no CG defect shown (the first finding, "mixed", was refuted).**

- The first finding said three changes together (truth builds, rootkeep 5, blend 0) give the switch.
- That flip needs dev11's keepswitches=1, which the live game did not have. On the as-played player the same three changes give Thunderbolt (truth) or Shadow Ball (truth-top).
- With keepswitches=1 at blend 0, opposing switches with root odds of about 0.000-0.002 set the worst case in 55-70% of world weight.
- The flip also depends on the seed: truth + rootkeep 5 + blend 0 gives Gholdengo at seeds 0 and 2 and Thunderbolt at seeds 1 and 3.
- At live blend 0.5, the reviewed builds never pick the switch (rootkeep 3 or 5, seeds 0-3, depth 4).
- Scorer off picks Thunderbolt too, with or without truth-top.
- No rule mask is involved. rules=0 opens Nasty Plot, which scores -0.11 to -0.12.

| Variant (Blizzard / Shadow Ball / Thunderbolt / Garchomp / Gholdengo) | Answer | Scores |
|---|---|---|
| asplayed | Thunderbolt | 0.024 / 0.085 / 0.117 / -0.414 / -0.163 |
| dev11 live config | Thunderbolt | -0.063 / -0.011 / 0.011 / -0.379 / -0.143 |
| truth | Thunderbolt | -0.145 / -0.111 / -0.107 / -0.500 / -0.261 |
| truth-top | Thunderbolt | -0.267 / -0.257 / -0.235 / -0.589 / -0.397 |
| asplayed + truth-top + rootkeep 5 | Thunderbolt | TB -0.110, Gholdengo -0.195 |
| truth-top + rootkeep 5 + depth 4 | Shadow Ball | SB -0.170, Gholdengo -0.324 |
| truth + rootkeep 5 + blend 0, seed 0 | Gholdengo | Gholdengo -0.440, TB -0.458 |
| same, seeds 1 / 3 | Thunderbolt | TB ahead by 0.156 / 0.101 |
| asplayed options + truth + rootkeep 5 + blend 0 | Thunderbolt | TB -0.123, Gholdengo -0.243 |
| asplayed options + truth-top + rootkeep 5 + blend 0 | Shadow Ball | SB -0.336, Gholdengo -0.340 |
| truth-top + rootkeep 5 + blend 0.25 | Gholdengo | Gholdengo -0.363, TB -0.410 |
| truth-top + scorer off | Thunderbolt | TB -4.74, SB -5.99 |

Open data fact: CG keeps Primarina worlds (Sitrus, Sash, Chesto, Lum) that the observed damage rules out. The 37% and 39% Thunderbolts fit only Assault Vest with 32 HP. Here, removing them does not change the answer.

**dev11.** No. dev11 still answers Thunderbolt. keepswitches=1 lowers every attack by about 0.10 but does not bring the switches closer.

**Evidence.** `...\primarina\` (b170107-seq1-b0\, b170107-seq1-all\, run_b0.py), `...\primarina-refute\` (seeds.py, ks.py, asp.py, seeds\, ks\, asp\).

---

## 6. gyarados: Thunderbolt without Mega against Gyarados

Run 20261205-170015-run, battle-2 (20261205T170945-390cc0c2). The reviewer asked whether the misjudged spreads of Gyarados (Impish 2 Atk) and Lucario (Timid 2 HP) changed any choice. Five requests were replayed (seqs 1-5, reply rows 8, 11, 14, 17, 20).

**What we chose.** Seq 2 (turn 3): Thunderbolt 0.2495 over Thunderbolt+Mega 0.2419. Live dropped level 3, so this was depth 2. The crit Thunderbolt KO'd Gyarados and Froslass Mega-evolved next turn. Seqs 1, 3, 4 and 5 (switch Froslass, Shadow Ball+Mega, Garchomp, Earthquake) are unchanged by any variant except as noted below.

**What was right.** Thunderbolt+Mega at seq 2: every depth-3 run picks it, and 8 of 10 seeds at depth 2. The miss had no visible cost.

**Cause: seed noise plus the depth cut (the first finding, "worlds/data", was refuted).**

- On the unchanged as-played builds at depth 2, seeds 1, 2, 3, 5, 6, 7, 8 and 9 pick +Mega (margins 0.049-0.077). Only seeds 0 (the live draw) and 4 pick plain Thunderbolt, by 0.0076 and 0.0002.
- The spread fix flips seed 0 by 0.006. Across seeds it moves the Mega margin by about 0.04, about the size of the seed noise.
- At seq 2 the spread effect comes from the back-row Lucario (weight 0.106), not Gyarados. Fixing Gyarados alone keeps Thunderbolt on seed 0.
- Seq 1: only truth-top flips to Gholdengo (0.400 vs 0.334 at seeds 1-2, robust). The cause is that build's item and moves (Rocky Helmet, no Dragon Dance), not its spread.
- No rule mask or network effect: closed sets match live everywhere, and scorer off agrees on every request.

Seq 2 at depth 2, as-played player (Thunderbolt / +Mega margin):

| Variant | Seeds giving +Mega | Notes |
|---|---|---|
| as-played builds | 8 of 10 | seed 0: TB 0.2495 vs +Mega 0.2419 (live, exact) |
| spread fix (both) | all tried (0-5) | seed 0 by 0.006; seeds 1-5 by 0.058-0.115 |
| Gyarados fix only | seed 0: no (0.2903 vs 0.2857) | seeds 1-4: +Mega |
| Lucario fix only | seed 0: yes, by 0.0037 | |
| truth | seed 0: +Mega 0.467 / 0.379 | |
| truth-top | seeds 1-3: Blizzard+Mega | still a Mega answer |
| any build, depth 3 | always +Mega | truth 0.381 vs 0.202 |

Facts that stand (for CG; they do not explain this decision):

- After Earthquake did 83 to Froslass, seq 2-5 worlds still held about 35-38% Impish 2 Atk Gyarados. The reviewer computes 61-72 damage for those.
- After Shadow Ball did 62% to Lucario-Mega-Z, the seq 5 worlds were 100% Timid 2 HP Lucario, which the reviewer computes at 66-78%.
- Speed evidence lowered Lucario's Speed points from 32 to 1 but kept the Timid nature.

**dev11.** No. dev11 does not drop these worlds. The current builds file still has Gyarados 37% Impish and Lucario 80% Timid 2 HP. At depth 3, seq 2 gives +Mega on dev10 options too, so that is depth, not dev11.

**Evidence.** `...\gyarados\` (seq1-seq5\, extra\, spreadfix\), `...\gyarados-refute\` (seeds.py, rows-seq2-d2.jsonl).

---

## Summary

### Causes, after the skeptic's review

Eight decisions in six cases.

| Cause | Decisions | Which |
|---|---|---|
| Worlds/data alone | 1 | dragapult (no Scarf Dragapult in the builds) |
| Worlds/data plus search | 1 | emboar (slow-only Emboar builds; blend 0.5 and root pruning keep Shadow Ball on correct data) |
| Search settings (depth horizon, blend, seed noise, budget cut) | 4 | pingpong turns 9 and 10, skarmory, gyarados seq 2 |
| Rule masks | 1 | pingpong turn 11 (maxswitches=3 allowed the third switch; the position was lost either way) |
| Network values | 0 | two first findings blamed the network (pingpong turn 9, emboar); both were refuted |
| No defect shown | 1 | primarina |

dev11 alone changes none of the eight answers. Two could change only by accident: skarmory (a budget cut to depth 1 or 2) and pingpong turn 11 (pcsa's own config change to maxswitches=2).

### Facts CG needs

pcsa does not design fixes. These are the observed facts.

**Search**

1. Depth 3 often disagrees with depths 2 and 4. Pingpong turn 9: depth 3 switches, depths 2 and 4 attack. Skarmory: only depth 3 picks Golisopod. Pingpong turn 10: depth 3 + truth attacks, depth 4 + truth switches.
2. Many margins are inside seed noise. Skarmory 0.001-0.042 (one dev11 seed flips). Gyarados seq 2: 8 of 10 seeds pick the other answer. Emboar at blend 0.8: Garchomp at 1 of 5 seeds.
3. Root pruning uses one-turn values, which sit far below deeper values. Emboar: Garchomp 0.65 at one turn, 0.83 deeper; whether it is kept is random even on truth (2 of 4 seeds). Primarina: at truth-top + blend 0 + rootkeep 3, Gholdengo had the highest one-turn score (-0.458) but was not kept.
4. With blend below 1, the worst-case term can be set by replies with 0-2% odds. Emboar: Drain Punch+Mega and Close Combat+Mega (about 0.01-0.02 odds), values 0.76-0.98 for the same build. Primarina: with keepswitches=1, opposing switches at 0.000-0.002 odds set the worst case in 55-70% of world weight at blend 0.
5. Scores of actions not kept at the root are shallower and not comparable with kept ones (pingpong blend 0: Blizzard -0.775 shown, not kept).
6. keepswitches=1 enlarges the search: 4.1 times the positions in skarmory (35,624 vs 8,785), 1.5 times in emboar (22,641 vs 15,148). At 9000 ms the reached depth then depends on machine speed.
7. Lookahead depth 4 with budget_ms=0, worlds 24, keepswitches=1 crashed the process (exit 139) on primarina seq 1 and on dragapult full truth. Likely memory under machine load.
8. Under load, budget_ms 60000 still dropped levels. Only budget_ms=0 runs are repeatable.

**Rule masks**

9. boost_ko closed Nasty Plot at pingpong turn 10. Opened, the search rates it -0.636 against -0.867 for the move played. The opponent's likeliest move was Sucker Punch, which fails against a status move.
10. maxswitches=2 (current pcsa config) is the only thing that makes pingpong turn 11 attack. With rules=1 (maxswitches=3) every variant switches. Its effect across all replays has not been measured.

**Worlds**

11. Worlds are not pruned by damage evidence. Primarina: Sitrus, Sash, Chesto and Lum worlds survived 37% and 39% Thunderbolts that fit only Assault Vest + 32 HP. Gyarados: Impish 2 Atk survived an 83-damage Earthquake. Lucario: Timid 2 HP survived a 62% Shadow Ball. None of these changed a decision here.
12. Speed evidence lowered Lucario's Speed points (32 to 1) but kept the Timid nature.
13. After Dragapult outsped 231-Spe Garchomp, the worlds kept only builds of at most 213 Spe, because no Scarf build existed in the file.
14. Lookahead with a scorer refuses `oracle=` and `sets=` (CGError), so the oracle variant cannot run in these replays.

### Facts for pcsa

- The builds data was correct for what had been seen. Dragapult had no Scarf prior at play time; the current file has 12.5%, which does not change the decision. Emboar's builds at play time were slow only; the current store is fast. The Golisopod Iron Head weight (21%) matched the data and was not a defect.
- Battle 20261205T180103-990397f8 has no reviewed builds in assets/sets/builds_md.json.
- tools/replay_variants.truth_tables raises SystemExit when a battle has no reviewed builds. This stops the whole `--variants all` sweep.
- Budget-bound replay variants are unreliable while other jobs load the CPU. Use budget_ms=0 for comparisons. A "depth-4" label can hide a depth-3 result (budget.cut = dropped_level_4).

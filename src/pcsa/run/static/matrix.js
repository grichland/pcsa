/* pcsa watch: the decision matrix of CG's lookahead. Their replies run across the top (4 moves, then 5 switches);
   our 11 actions run down the side (4 moves, the same 4 with Mega Evolution, 3 switches). A cell says how our
   action does if they answer with that column, and SCORE is lookahead's final score per action.
   A new decision plays once: columns, cells, then the row played. */
const MX = { megaAt: 4, switchAt: 8, reach: 1.2 };
const MX_T = { col: 35, cells: 420, rank: 55, row: 7, bars: 960, bar: 22, ring: 1380, done: 3200 };
const KIND = { forced: "forced switch", action: "turn action", team: "team preview" };
const mxSeen = new Set(); // "battle:sequence" of every decision already drawn: none of them animates again
let mxTimer = null;

const mxMs = (ms) => (ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${ms.toFixed(0)} ms`);
const orderLabel = (kind, label) => (kind === "switch" ? `⇄ ${label}` : label);
const rowKind = (i) => (i >= MX.switchAt ? "switch" : i >= MX.megaAt ? "mega" : "move");
const rowName = (m, i) => orderLabel(rowKind(i) === "switch" ? "switch" : "move", m.row_labels[i]);
const mxBest = (keys, of) => keys.reduce((best, k) => (best === null || of[k] > of[best] ? k : best), null);

function mxStat(label, value, message, fraction, tone) {
  const stat = tip(node("span", `mx-stat${tone ? ` ${tone}` : ""}`), message);
  stat.append(node("small", "", label), node("b", "", value));
  if (isNum(fraction)) {
    const track = node("span", "mx-stat-bar");
    const fill = node("i");
    fill.style.width = `${clamp01(fraction) * 100}%`;
    track.append(fill);
    stat.append(track);
  }
  return stat;
}

function mxStats(decision) {
  const n = decision.notes || {};
  const m = n.matrix;
  const stats = [];
  if (isNum(n.v)) {
    const chance = winChance(n.v);
    stats.push(mxStat("Win chance", pct(chance), `The scorer's value of this position (the worlds' weighted mean of their roots' values) is ${signed(n.v, 2)} (+1 a win, −1 a loss): a win chance of about ${pct(chance)}`, chance, chance >= 0.5 ? "up" : "down"));
  }
  if (isLook(m)) {
    stats.push(mxLookStat(m));
    if (isScorer(m)) stats.push(mxScorerStat(m.scorer || {}));
    const closed = m.rows.map((_, i) => (m.rule_closed?.[i] ? `${m.row_labels[i]}: ${m.closed_rule?.[i] || "a rule"}` : null)).filter(Boolean);
    if (closed.length) stats.push(mxStat("Rule masks", `${closed.length} closed`, `Rule masks closed these actions before lookahead searched: ${closed.join(" · ")}`));
  }
  if (isNum(n.ms)) stats.push(mxStat("Decided in", mxMs(n.ms), "Time the player took to decide"));
  (n.rest || []).filter((r) => r.key === "retry").forEach(() => stats.push(mxStat("Retry", "same turn", "The same turn was asked again (a re-read screen or a rejected tap): this decision replaced the earlier one")));
  return stats;
}

/** The line under the hero on a same-turn retry CG answered again (the matrix is the earlier decision's), else on a
    fallback: who played and why. */
function mxBanner(decision) {
  const n = decision.notes || {};
  const banner = el("mx-banner");
  banner.hidden = !n.fallback && !n.again;
  banner.className = `mx-banner ${n.fallback ? "is-fallback" : "is-again"}`;
  if (!n.fallback && n.again) {
    const of = n.again.sequence;
    banner.replaceChildren(node("b", "", "SAME TURN"), node("span", "", "Same turn again: Champions Gym's earlier answer was played"), node("em", "", isNum(of) ? `matrix of decision #${of}` : "no earlier matrix found"));
    tip(banner, "The action screen came back in the same turn (the taps may not have gone through), so Champions Gym played its earlier answer again without a new search. The matrix shown is the earlier decision's.");
    return;
  }
  if (!n.fallback) return;
  const by = (n.rest || []).filter((r) => r.key === "fallback" || r.key === "fallback_rule").map((r) => r.value).join(" · ");
  banner.replaceChildren(node("b", "", "FALLBACK"), node("span", "", n.why || "the player did not decide; a fallback did"), ...(by ? [node("em", "", `played by ${by}`)] : []));
  tip(banner, isLookRule(n.rule) ? "Lookahead's search failed for this decision: max damage answered, for the reason shown" : "The player did not decide this one: a fallback did, for the reason shown");
}

/* ---------------------------------------------------------------- CG's lookahead (scale: "lookahead")
   Its numbers are reward sums (Pokémon standing, HP, ±100 for a won or lost game), not win chances: cells are
   coloured against the largest number in the matrix and printed as given. A column's share is the weight of the
   worlds (their three and builds as lookahead takes them) that hold the reply, not a chance they play it. */
const isLook = (m) => m?.scale === "lookahead" || m?.scale === "scorer";
/* With a scorer (scale: "scorer") the numbers are expected results on the scorer's scale (bottom a lost game, top a
   won one), coloured from its middle; p_cols are their reply odds merged over the worlds. */
const isScorer = (m) => m?.scale === "scorer";
const isLookRule = (rule) => /^lookahead\b/.test(rule || "");
const lookNum = (v, digits = 1) => (isNum(v) ? signed(Number(v.toFixed(digits)), digits) : "–");
/** [middle, half range] of the scorer's scale; [0, 1] when it has none. */
function scorerSpan(m) {
  const s = m?.scorer?.scale;
  return Array.isArray(s) && isNum(s[0]) && isNum(s[1]) && s[1] > s[0] ? [(s[0] + s[1]) / 2, (s[1] - s[0]) / 2] : [0, 1];
}
const scaleEnd = (v) => signed(v, Number.isInteger(v) ? 0 : 2);
const scaleWords = (m) => { const s = m?.scorer?.scale; return Array.isArray(s) && isNum(s[0]) && isNum(s[1]) ? `${scaleEnd(s[0])} lost, ${scaleEnd(s[1])} won` : "−1 lost, +1 won"; };

/** The scorer's line of the header: positions asked and its time, the rest in the tooltip. */
function mxScorerStat(s) {
  const n = (v) => (isNum(v) ? String(Math.round(v)) : "?");
  const own = Object.entries(s.notes || {}).map(([k, v]) => `${k} ${Array.isArray(v) ? v.join("–") : v}`).join(", ");
  const time = isNum(s.scorer_ms) ? mxMs(s.scorer_ms) : "?";
  return mxStat("Scorer", `${n(s.positions)} positions · ${time}`, `The scorer valued ${n(s.positions)} positions in one call: ${n(s.history)} history entries (earlier requests per world), ${n(s.replaced)} leaves reached through replacements played on${isNum(s.between) ? `, ${n(s.between)} of our replace requests inside lines` : ""}; ${n(s.capped)} lines left out at the cap, ${n(s.ended)} lines ended the game. Building the positions took ${isNum(s.obs_ms) ? mxMs(s.obs_ms) : "?"}, the scorer ${time}. Blend ${isNum(s.blend) ? s.blend : "?"}: SCORE is blend × the odds-weighted mean over their replies + (1 − blend) × their best reply.${own ? ` Scorer's notes: ${own}.` : ""}`);
}

/** The header line of a lookahead search: worlds, depth, engine steps and time. */
function mxLookStat(m) {
  const s = m.lookahead || {};
  const time = isNum(s.ms) ? ` in ${mxMs(s.ms)}` : "";
  const steps = isNum(s.steps) ? `, ${Math.round(s.steps)} engine steps` : "";
  const out = s.left_out ? ` ${s.left_out} other ${s.left_out === 1 ? "reply" : "replies"} of theirs did not fit the columns.` : "";
  const unit = isScorer(m) ? ` Its numbers are the scorer's expected results (${scaleWords(m)}).` : " Its numbers are reward sums, not win chances.";
  return mxStat("Lookahead", `${s.world_count ?? "?"} worlds · depth ${s.depth ?? "?"}`, `Lookahead searched ${s.depth ?? "?"} turn${s.depth === 1 ? "" : "s"} deep in ${s.world_count ?? "?"} worlds (each one set of their three and their builds, with a weight)${steps}${time}.${unit}${out}`);
}

function mxLookColumn(m, j, order, top) {
  const col = node("div", `mx-col is-${m.col_kind[j] === "switch" ? "switch" : "move"}`);
  col.style.setProperty("--d", `${order * MX_T.col}ms`);
  const share = m.col_share?.[j];
  const odds = isScorer(m) && isNum(m.p_cols?.[j]) ? m.p_cols[j] : null;
  const nums = node("span", "mx-cnums");
  if (odds !== null) nums.append(node("b", "mx-cnum", pct(odds)));
  nums.append(node("b", `mx-cnum${odds !== null ? " is-share" : ""}`, isNum(share) ? `in ${pct(share)}` : "–"));
  const bars = node("span", "mx-cbars");
  const bar = node("span", `mx-cbar${odds !== null ? "" : " is-share"}`);
  const fill = node("i");
  fill.style.height = `${clamp01(odds !== null ? odds / top : share ?? 0) * 100}%`;
  bar.append(fill);
  bars.append(bar);
  const name = node("span", "mx-cname");
  if (m.shown[j]) name.append(node("i", "dot-shown"));
  name.append(node("span", m.believed?.[j] ? "is-believed" : "", m.col_labels[j]));
  col.append(nums, bars, name);
  const does = m.col_kind[j] === "switch" ? `They switch to ${m.col_labels[j]}` : `They use ${m.col_labels[j]}`;
  const held = m.shown[j] ? "a move they have shown" : m.col_kind[j] === "switch" ? "a switch" : "not shown yet: a move some worlds give them";
  const likely = odds !== null ? ` The scorer's odds that they play it: ${pct(odds)} (each world's odds times its weight, added up).` : "";
  return tip(col, `${does} (${held}): held in ${pct(share)} of lookahead's worlds, by weight. That is how many of its worlds have this reply, not a chance they play it.${likely}`);
}

function mxLookCell(m, i, j, reach, rowOrder, at) {
  const v = m.cells[i][j];
  const [mid] = scorerSpan(m);
  const cell = node("span", "mx-cell");
  cell.tabIndex = -1;
  cell.setAttribute("role", "cell");
  if (!m.legal[i] || m.rule_closed?.[i]) return cell;
  cell.textContent = lookNum(v, isScorer(m) ? 2 : 1);
  cell.style.setProperty("--d", `${MX_T.cells + at * MX_T.rank + rowOrder * MX_T.row}ms`);
  if (!isNum(v)) return tip(cell, `${m.row_labels[i]} against ${m.col_labels[j]}: no number (the step failed in every world that has this reply)`);
  const a = Math.min(1, Math.abs(v - mid) / reach);
  if (a > 0.02) {
    cell.classList.add(v > mid ? "pos" : "neg");
    cell.style.setProperty("--a", `${Math.round((0.14 + 0.78 * a ** 0.85) * 100)}%`);
  }
  const odds = isNum(m.p_cols?.[j]) ? ` They play it ${pct(m.p_cols[j])} of the time by the scorer's odds.` : "";
  if (isScorer(m)) return tip(cell, `${m.row_labels[i]} against ${m.col_labels[j]}: ${lookNum(v, 2)}, the scorer's expected result after this pair (${scaleWords(m)}), played on to our next turn; in each world a move and its Mega variant weighted by that world's odds, then the weighted mean over the worlds that have this reply.${odds}`);
  return tip(cell, `${m.row_labels[i]} against ${m.col_labels[j]}: ${lookNum(v)}, lookahead's one-turn score for this pair (the change in Pokémon standing and HP; ±100 is a won or lost game), the weighted mean over the worlds that have this reply. Not a win chance.`);
}

function mxLookRow(m, i, rowOrder, cols, reach, best, groupStart) {
  const kind = rowKind(i);
  const rule = m.rule_closed?.[i] ? m.closed_rule?.[i] || "a rule" : null;
  const row = node("div", `mx-row is-${kind}${m.legal[i] ? "" : " is-illegal"}${rule ? " is-masked" : ""}${i === m.played ? " is-played" : ""}${groupStart ? " is-group" : ""}`);
  row.setAttribute("role", "row");
  const label = node("span", "mx-rl");
  label.append(node("span", "nm", rowName(m, i)));
  if (rule) label.append(node("span", "mx-tag is-mask", "closed"));
  const why = rule ? ` · closed by the rule ${rule}: not searched and not playable this turn` : m.legal[i] ? "" : " · not legal this turn";
  tip(label, `${kind === "switch" ? `Switch to ${m.row_labels[i]}` : m.row_labels[i]}${why}${i === m.played ? " · the action played" : ""}`);
  row.append(label);
  cols.forEach((j, at) => {
    if (at > 0 && m.col_kind[j] !== m.col_kind[cols[at - 1]]) row.append(node("span", "mx-div"));
    row.append(mxLookCell(m, i, j, reach, rowOrder, at));
  });
  const score = m.scores?.[i];
  const cell = node("b", `mx-sc${i === best ? " is-best" : ""}`);
  cell.setAttribute("role", "cell");
  cell.style.setProperty("--d", `${MX_T.bars + rowOrder * MX_T.bar}ms`);
  if (m.legal[i] && !rule && isScorer(m)) {
    cell.textContent = lookNum(score, 2);
    tip(cell, isNum(score)
      ? `${m.row_labels[i]} ${lookNum(score, 2)}: per world, blend × its odds-weighted mean over their replies + (1 − blend) × their best reply; then the worlds' weighted mean (${scaleWords(m)})${i === best ? " · the highest" : ""}`
      : `${m.row_labels[i]}: no score (every line of it was left out)`);
  } else if (m.legal[i] && !rule) {
    cell.textContent = lookNum(score);
    tip(cell, isNum(score)
      ? `${m.row_labels[i]} ${lookNum(score)}: lookahead's score for this action over ${m.lookahead?.depth ?? "its"} turns, the weighted mean over its worlds (a reward sum, not a win chance)${i === best ? " · the highest" : ""}`
      : `${m.row_labels[i]}: no score (not searched to the full depth)`);
  }
  row.append(cell);
  return row;
}

/** Lookahead's matrix: our searched and closed actions down the side, their replies merged over the worlds across
    the top, and SCORE, its final score per action. */
function mxLookGrid(m) {
  const megaLegal = m.legal.slice(MX.megaAt, MX.switchAt).some(Boolean);
  const rows = m.rows.map((_, i) => i).filter((i) => m.rows[i] && (rowKind(i) !== "mega" || megaLegal));
  const cols = m.cols.map((_, j) => j).filter((j) => m.cols[j] && m.col_legal?.[j] !== false);
  const drawn = rows.filter((i) => m.legal[i] && !m.rule_closed?.[i]).flatMap((i) => cols.map((j) => m.cells[i][j])).filter(isNum);
  const reach = isScorer(m) ? scorerSpan(m)[1] * MX.reach : Math.max(1e-9, ...drawn.map(Math.abs));
  const top = Math.max(0.4, ...cols.map((j) => (isNum(m.p_cols?.[j]) ? m.p_cols[j] : 0)));
  const best = mxBest(rows.filter((i) => isNum(m.scores?.[i]) && !m.rule_closed?.[i]), m.scores || []);
  const moves = cols.filter((j) => m.col_kind[j] !== "switch").length;
  const switches = cols.length - moves;
  const parts = ["var(--mx-label)"];
  if (moves) parts.push(`repeat(${moves}, minmax(0, 1fr))`);
  if (moves && switches) parts.push("var(--mx-gap)");
  if (switches) parts.push(`repeat(${switches}, minmax(0, 1fr))`);
  parts.push(cols.length ? "var(--mx-score)" : "minmax(0, 1fr)");
  const grid = el("mx-grid");
  grid.style.setProperty("--mx-cols", parts.join(" "));
  grid.dataset.rows = rows.length;
  const head = node("div", "mx-head");
  const corner = node("span", "mx-corner");
  corner.append(sideTag("opp", cols.length ? "THEIRS →" : "THEY DO NOT CHOOSE"), sideTag("you", "OURS ↓"));
  head.append(corner);
  cols.forEach((j, at) => {
    if (at > 0 && m.col_kind[j] !== m.col_kind[cols[at - 1]]) head.append(node("span", "mx-div"));
    head.append(mxLookColumn(m, j, at, top));
  });
  if (isScorer(m)) head.append(tip(node("span", "mx-shead", "SCORE"), `Lookahead's score for each of our actions with the scorer: per world, blend ${m.scorer?.blend ?? ""} × the cells weighted by that world's odds of their replies + the rest × their best reply, then the worlds' weighted mean. An expected result (${scaleWords(m)}); the highest is marked.`));
  else head.append(tip(node("span", "mx-shead", "SCORE"), `Lookahead's score for each of our actions: ${m.lookahead?.depth ?? "its"} turns searched, the worlds' weighted mean. A cell is only the first turn's score against that reply, so a row's cells need not add up to its SCORE. Reward sums, not win chances; the highest is marked.`));
  const body = node("div", "mx-rows");
  rows.forEach((i, at) => body.append(mxLookRow(m, i, at, cols, reach, best, at > 0 && rowKind(i) !== rowKind(rows[at - 1]))));
  grid.replaceChildren(head, body);
}

/** How a world kept on its c<three>-d<draw> part changed its id since the last search. */
const worldChange = (c) => [c.redrawn ? "redrawn" : null, { new: "repaired", changed: "repaired again", removed: "repair undone" }[c.repair] || null].filter(Boolean).join(", ");

/** A world member's chip: species and item; a speed repair and dropped facts are marked, a repaired build never
    reads as one seen in the builds table. */
function worldMon(mon) {
  const chip = node("span", `mx-mon${mon.shown ? " is-shown" : ""}${mon.repaired ? " is-repaired" : ""}`, mon.name);
  if (mon.item) chip.append(node("small", "", mon.item));
  if (mon.repaired) chip.append(node("small", "mx-flag", "speed fixed"));
  if (mon.dropped?.length) chip.append(node("small", "mx-flag", `${plural(mon.dropped.length, "fact")} dropped`));
  const said = [`${mon.name}: ${mon.shown ? "seen in this battle" : "not seen yet"}${mon.item ? `, holding ${mon.item}` : ""}`];
  if (mon.repaired) said.push(`a repaired build, not one seen in the builds table: lookahead changed its nature and Speed points to fit the turn order seen (${repairText(mon.repaired)})`);
  else if (mon.given) said.push("a build the table does not hold, or one given");
  if (mon.dropped?.length) said.push(`facts set aside because no build passed them all: ${mon.dropped.map(factText).join(", ")}`);
  return tip(chip, said.join("; "));
}

/** The worlds' summary: count, worlds gone and changed since the last search, builds passed over, and the worlds
    with a speed repair or dropped facts. */
function worldsSummary(w) {
  const replaced = w.replaced || [];
  const changed = w.changed || [];
  const repaired = w.list.filter((world) => world.three.some((mon) => mon.repaired)).length;
  const dropped = w.list.filter((world) => world.three.some((mon) => mon.dropped?.length)).length;
  const reasons = Object.entries(w.reasons || {}).map(([k, n]) => `${k} ${n}`).join(", ");
  return [plural(w.list.length, "world"), w.replaced === null ? null : replaced.length ? `${replaced.length} gone since the last search` : "none gone since the last search",
    changed.length ? `${changed.length} redrawn or repaired` : null,
    w.passed_over ? `${plural(w.passed_over, "build")} passed over${reasons ? ` (${reasons})` : ""}` : null,
    repaired ? `a speed repair in ${plural(repaired, "world")}` : null, dropped ? `facts dropped in ${plural(dropped, "world")}` : null].filter(Boolean).join(" · ");
}

/** The worlds under the matrix: each one's weight and three, the builds passed over by kind, and the worlds gone or
    changed since the previous search of this battle. Closed by default; it stays as the viewer left it. */
function renderWorlds(m) {
  const box = el("mx-worlds");
  const w = isLook(m) ? m.worlds : null;
  box.hidden = !w?.list?.length;
  if (box.hidden) return;
  const replaced = w.replaced || [];
  const was = Object.fromEntries((w.changed || []).map((c) => [c.to, c]));
  el("mx-worlds-sum").replaceChildren(node("b", "", "Worlds"), node("span", "", worldsSummary(w)));
  tip(el("mx-worlds-sum"), "Each world is one set of their three and their builds that lookahead searched, with a weight (with a scorer: its win chance and their likeliest replies). A world is the same world while its c<three>-d<draw> part stays: a reveal can redraw a build (r grows) and a speed repair changes the s suffix. Builds passed over: builds the draw preferred that a reveal or an evidence check now rules out, by kind.");
  const lines = [];
  const kinds = Object.entries(w.reasons || {});
  if (kinds.length) lines.push(tip(node("div", "mx-world is-why", `Ruled out by: ${kinds.map(([k, n]) => kindText(k, n)).join(" · ")}`), "Builds passed over, by the kind of reveal or evidence check that rules them out, as Champions Gym names it"));
  w.list.forEach((world) => {
    const line = node("div", "mx-world");
    line.append(tip(node("code", "", world.id), `World ${world.id}: c = their three by preview index, d = draw, r = builds passed over, s = a speed repair`), node("b", "", pct(world.share ?? world.weight)));
    if (isNum(world.win)) line.append(tip(node("span", "mx-wwin", `win ${pct(world.win)}`), `The scorer's value of the position in this world, as a win chance: ${pct(world.win)}`));
    const three = node("span", "mx-three");
    world.three.forEach((mon) => three.append(worldMon(mon)));
    line.append(three);
    const change = was[world.id];
    if (change) line.append(tip(node("span", "mx-was", worldChange(change) || "changed"), `The same world as ${change.from} in the last search (${worldChange(change) || "its id changed"})`));
    const replies = (world.replies || []).filter((r) => isNum(r.p)).map((r) => `${orderLabel(r.kind, r.name)} ${pct(r.p)}`);
    if (replies.length) line.append(tip(node("span", "mx-wodds", replies.join(" · ")), "Their likeliest replies in this world, with the scorer's odds"));
    lines.push(line);
  });
  if (replaced.length) {
    const gone = node("div", "mx-world is-gone");
    gone.append(node("span", "", "Gone since the last search:"), ...replaced.map((id) => node("code", "", id)));
    lines.push(tip(gone, "Worlds of the last search whose three is no longer possible or whose draw is gone"));
  }
  el("mx-worlds-body").replaceChildren(...lines);
}

/** In place of the grid when the decision has no matrix (a fallback, a reply CG answered without a search, or a
   player that records none). */
function mxAlt(decision, legacy) {
  const n = decision.notes || {};
  const alt = el("mx-alt");
  const what = decision.label || decision.order || "the action sent";
  const played = decision.order_kind === "switch" ? `a switch to ${what}` : what;
  const lead = node("p", "mx-alt-lead", legacy ? "This run's records carry no matrix." : n.again
    ? `Same turn again: Champions Gym's earlier answer was played (${played}); no earlier matrix was found.`
    : n.unsearched === "single"
    ? `One choice: Champions Gym answered without a search and played ${played}.`
    : n.unsearched
    ? `Nothing to search: Champions Gym answered without a search and played ${played}.`
    : n.fallback && isLookRule(n.rule)
    ? `No matrix: ${n.why || "lookahead's search failed"}; max damage answered.`
    : n.fallback
    ? `A fallback decided this turn, so there is no matrix${n.why ? `: ${n.why}` : ""}.`
    : n.rule ? `No matrix was recorded for this decision (rule: ${n.rule}).` : "No matrix was recorded for this decision.");
  const legal = node("div", "legal");
  (decision.legal || []).forEach((o) => {
    const chosen = o.order === decision.order;
    const chip = node("span", `opt${chosen ? " is-chosen" : ""}${o.kind === "switch" ? " is-switch" : ""}`);
    chip.append(node("span", "n", orderLabel(o.kind, o.label)));
    if (chosen) chip.append(node("span", "p", "played"));
    legal.append(tip(chip, `${o.kind === "switch" ? `Switch to ${o.label}` : o.label}: ${chosen ? "the action sent" : "legal, not chosen"} (${o.order})`));
  });
  alt.replaceChildren(lead, node("div", "sub-head", `Legal actions · ${(decision.legal || []).length}`), legal);
}

/** Start the one-shot animation: the CSS under .is-playing reads each element's --d delay. */
function mxPlay() {
  const tileEl = el("t-matrix");
  window.clearTimeout(mxTimer);
  tileEl.classList.remove("is-playing");
  tileEl.style.setProperty("--t-ring", `${MX_T.ring}ms`);
  tileEl.style.setProperty("--t-hero", `${MX_T.ring + 60}ms`);
  void tileEl.offsetWidth; // restart
  tileEl.classList.add("is-playing");
  mxTimer = window.setTimeout(() => tileEl.classList.remove("is-playing"), MX_T.done);
}

function mxStop() {
  window.clearTimeout(mxTimer);
  el("t-matrix").classList.remove("is-playing");
}

function renderMatrix(state, isPinned) {
  const decision = state.decision;
  const picked = state.preview?.names?.length ? `Team picked: ${state.preview.names.join(", ")}. The matrix appears with the first decision of the battle.` : null;
  const waiting = picked || (state.battle ? "Waiting for this battle's first decision" : "Waiting for the first decision");
  tile("t-matrix", Boolean(decision), waiting, "mx-empty");
  const shownMatrix = decision?.notes?.matrix;
  el("mx-legend").hidden = !shownMatrix;
  el("mx-key-believed").hidden = !shownMatrix?.believed?.some(Boolean);
  el("mx-key-share-what").textContent = isScorer(shownMatrix) ? "worlds that hold the reply · N% over it: their odds by the scorer" : "share of lookahead's worlds that hold the reply, not a chance they play it";
  el("mx-key-cells").textContent = isScorer(shownMatrix) ? `cells and SCORE: expected result, ${scaleWords(shownMatrix)} · SCORE weighs their odds and their best reply` : "cells: the first turn only · SCORE: the whole search, so they can differ in sign";
  tip(el("mx-legend"), isScorer(shownMatrix)
    ? "Each cell: the scorer's expected result of our action (row) against their reply (column), played on to our next turn, between a lost and a won game. The number over a column is their odds by the scorer. Hover a cell for the number."
    : "Each cell: lookahead's one-turn score of our action (row) against their reply (column), a reward sum coloured against the largest number in this matrix. Not a win chance. Hover a cell for the number.");
  if (!decision) {
    el("mx-meta").textContent = "";
    el("mx-badge").replaceChildren();
    el("mx-worlds").hidden = true;
    drawn.matrix = null;
    return;
  }
  const key = `${state.battle?.index}:${decision.sequence}`;
  const fresh = !mxSeen.has(key);
  mxSeen.add(key);
  // The timing and the timestamp are left out: they arrive after the decision and must not redraw it mid-animation.
  if (!changed("matrix", [key, decision.notes, decision.order, decision.label, decision.kind, decision.turn, decision.degrade, decision.legal, state.active?.name, state.legacy])) return;
  const n = decision.notes || {};
  const m = n.matrix;
  const label = KIND[decision.kind] || "decision";
  const ours = state.active?.name;
  el("mx-kind").replaceChildren(...(ours ? [sideTag("you"), node("span", "nm", ours), node("span", "", `· ${label}`)] : [node("span", "", title(label))]));
  el("mx-action").textContent = orderLabel(decision.order_kind, decision.label || decision.order || "Decision recorded");
  tip(el("mx-action"), `The action the agent sent to the game (${decision.order})`);
  el("mx-meta").textContent = `Turn ${decision.turn ?? "--"} · ${timeLabel(decision.ts)}`;
  tip(el("mx-meta"), `Decision turn and when it was recorded${decision.reason ? ` (${decision.reason})` : ""}`);
  el("mx-badge").replaceChildren(degradeBadge(decision.degrade));
  el("mx-stats").replaceChildren(...mxStats(decision));
  mxBanner(decision);
  el("t-matrix").classList.toggle("is-fallback", Boolean(n.fallback));
  el("mx-grid").hidden = !m;
  el("mx-alt").hidden = Boolean(m);
  if (m) mxLookGrid(m);
  else mxAlt(decision, Boolean(state.legacy));
  renderWorlds(m);
  if (fresh && !isPinned) mxPlay();
  else mxStop();
}

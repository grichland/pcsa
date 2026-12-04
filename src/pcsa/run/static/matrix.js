/* pcsa watch: the decision matrix. Their kept actions run across the top (4 moves, then 5 switches) with the
   probability of each; our 11 actions run down the side (4 moves, the same 4 with Mega Evolution, 3 switches).
   A cell says how good our action is if they answer with that column. SCORE is a row weighed by their
   probabilities, the bar on the right is our final policy, and FOR THEM is a column weighed by our policy.
   "Their actions considered" weighs only their N most likely actions and shows what we would then pick.
   "Trust in the prediction" takes their probabilities at another temperature first (higher: flatter, a hedge).
   A new decision plays once: columns, cells (most likely column first), row bars, then the row played. */
const MX = { megaAt: 4, switchAt: 8, reach: 1.2 };
const MX_T = { col: 35, cells: 420, rank: 55, row: 7, bars: 960, bar: 22, ring: 1380, overrideGap: 620, done: 3200 };
const MX_TOPS = [0, 5, 3, 2, 1]; // their actions considered: 0 is all of them
const MX_TOP_KEY = "pcsa-mx-top";
const MX_OPPS = [0.5, 0.75, 1, 1.5, 2, 3, 5]; // trust in the prediction: the temperature on their probabilities
const MX_OPP_KEY = "pcsa-mx-opp";
const KIND = { forced: "forced switch", action: "turn action", team: "team preview" };
const mxSeen = new Set(); // "battle:sequence" of every decision already drawn: none of them animates again
let mxTimer = null;
let mxTop = mxReadTop();
let mxOpp = mxReadOpp(); // null: their probabilities as recorded
let mxShown = null; // the matrix on screen: the controls redraw it without a new decision
let mxSrc = "net"; // whose cells the grid shows: the network's, or the search's

/** The matrix the grid draws: the network's, or with the search's cells, column weights and strategy in place. */
function mxSource(m) {
  const s = m.search;
  if (mxSrc !== "search" || !s?.cells) return m;
  return { ...m, cells: s.cells, p_cols: s.p_cols, probs: s.probs, tau: null, from_search: true };
}

const mxMs = (ms) => (ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${ms.toFixed(0)} ms`);
const mxStopped = (why) => ({ clear: " It stopped early: one action was clearly ahead.", even: " It stopped early: the best actions were level." })[why] || "";

/** The rule that made the pick from the matrix (cg.choice), and whether it changed the network's own pick. */
function mxChoiceStat(c) {
  if (!c) return null;
  const k = (n, what) => (n ? `their ${n} likeliest ${what}` : `all their ${what}`);
  const ours = c.top_ours ? `, among our ${c.top_ours} likeliest actions` : "";
  return mxStat("Rule", c.rule, `Our pick is made by the ${c.rule} rule over ${k(c.top_theirs, "replies")}${ours}. ${c.changed ? "It changed the network's pick." : "It kept the network's pick."}`, null, c.changed ? "up" : undefined);
}

/** How the search ran: simulations, guesses of their team, time; or why the network's answer stood. */
function mxSearchStat(s) {
  if (!s) return null;
  if (!s.used) return mxStat("Search", "not used", `The search did not decide this turn: ${s.why || "no reason recorded"}. The network's own answer was played.`, null, "down");
  const dropped = s.dropped ? `, ${s.dropped} more dropped because the engine refused part of the guess` : "";
  const time = isNum(s.ms) ? ` in ${mxMs(s.ms)}${isNum(s.budget_ms) ? ` of a ${mxMs(s.budget_ms)} budget` : ""}` : "";
  return mxStat("Search", `${s.sims} sims · ${s.worlds} worlds`, `${s.sims} simulated lines${time}, over ${s.worlds} guesses of their hidden team${dropped}, up to ${s.depth} steps deep.${mxStopped(s.stopped)} ${s.changed ? "It changed the pick." : "It kept the network's pick."}`, null, s.changed ? "up" : undefined);
}

/** The row's SEARCH value: how often the search plays it at the root, over all its guesses of their team. */
function mxSearchCell(m, i, rowOrder) {
  const s = m.search;
  const cell = node("b", "mx-lk");
  cell.setAttribute("role", "cell");
  cell.style.setProperty("--d", `${MX_T.bars + rowOrder * MX_T.bar}ms`);
  if (!m.legal[i] || !s?.probs) return cell;
  const best = s.pick === i;
  cell.classList.toggle("is-best", best);
  cell.append(node("span", "", pct(s.probs[i])));
  const visits = isNum(s.visits?.[i]) ? ` (${s.visits[i]} of its ${s.sims} simulated lines started with it)` : "";
  const net = s.model_pick === i ? " · the network alone would pick this" : "";
  return tip(cell, `${m.row_labels[i]}: the search plays it ${pct(s.probs[i])} of the time${visits}${best ? " · the search's pick" : ""}${net}`);
}

const orderLabel = (kind, label) => (kind === "switch" ? `⇄ ${label}` : label);
const rowKind = (i) => (i >= MX.switchAt ? "switch" : i >= MX.megaAt ? "mega" : "move");
const rowName = (m, i) => orderLabel(rowKind(i) === "switch" ? "switch" : "move", m.row_labels[i]);
const topName = (top) => (top ? `Top ${top}` : "All");
const mxT = (t) => String(Number(t.toFixed(2))); // a temperature: 0.75, 1.5, 2
const mxTrec = (m) => (isNum(m.opp_temperature) && m.opp_temperature > 0 ? m.opp_temperature : 1); // not recorded: 1
/** The name of the what-if in use: All, Top 3, Trust ×2, Top 3 at trust ×2. */
const whatName = (what) => (what.reweighted ? `${what.top ? `${topName(what.top)} at trust` : "Trust"} ×${mxT(what.opp)}` : topName(what.top));
const mxNum = (v, digits = 2) => signed(Number(v.toFixed(digits)), digits); // never "−0.00"
const mxBest = (keys, of) => keys.reduce((best, k) => (best === null || of[k] > of[best] ? k : best), null);
/** [rule, reason] when a guard rule masked row i (rule_mode: mask), else null. */
const mxMasked = (m, i) => (Array.isArray(m.masked) && Array.isArray(m.masked[i]) ? m.masked[i] : null);

/** The choice of "their actions considered": ?top=N in the address, else the one remembered, else all. */
function mxReadTop() {
  let raw = new URLSearchParams(location.search).get("top");
  try { raw = raw ?? localStorage.getItem(MX_TOP_KEY); } catch (e) { /* storage blocked: all of them */ }
  const top = raw === null || raw === "" ? 0 : Number(raw);
  return MX_TOPS.includes(top) ? top : 0;
}

/** The choice of "trust in the prediction": ?opp=T in the address (any temperature above zero), else the step
    remembered, else null (as recorded). */
function mxReadOpp() {
  const asked = new URLSearchParams(location.search).get("opp");
  if (asked !== null && asked.trim() !== "" && Number.isFinite(Number(asked)) && Number(asked) > 0) return Number(asked);
  let kept = null;
  try { kept = localStorage.getItem(MX_OPP_KEY); } catch (e) { /* storage blocked: as recorded */ }
  return kept !== null && kept !== "" && MX_OPPS.includes(Number(kept)) ? Number(kept) : null;
}

/** What the matrix says with their probabilities taken at the temperature `opp` (null: as recorded) and only their
    `top` most likely columns counted (0: all of them, as the network does).
    base: p_j as recorded or, at another temperature, p_j ^ (T_rec / opp) scaled to add up to 1 over the columns
    (softmax(logits / T) ∝ p ^ (1 / T), so this is exact); weight: base_j, or base_j / Σ base of the `top` columns kept;
    score_i = Σ_j weight_j · cells[i][j] over the legal rows; best: the row with the highest score;
    policy: softmax(score / tau) over the legal rows, when tau is known. */
function mxWhatIf(m, cols, top, opp = null) {
  const trec = mxTrec(m);
  const reweighted = opp !== null && opp !== trec;
  const base = {};
  cols.forEach((j) => { base[j] = reweighted ? Math.max(0, m.p_cols[j]) ** (trec / opp) : m.p_cols[j]; });
  if (reweighted) {
    const total = cols.reduce((sum, j) => sum + base[j], 0);
    cols.forEach((j) => { base[j] = total > 0 ? base[j] / total : 1 / cols.length; });
  }
  const ranked = [...cols].sort((a, b) => base[b] - base[a] || m.p_cols[b] - m.p_cols[a] || a - b);
  const used = top ? ranked.slice(0, top) : ranked;
  const mass = used.reduce((sum, j) => sum + base[j], 0);
  const weight = {};
  used.forEach((j) => { weight[j] = !top ? base[j] : mass > 0 ? base[j] / mass : 1 / used.length; });
  const legal = m.legal.map((ok, i) => (ok && m.rows[i] && !mxMasked(m, i) ? i : -1)).filter((i) => i >= 0);
  const score = {};
  legal.forEach((i) => { score[i] = used.reduce((sum, j) => sum + weight[j] * m.cells[i][j], 0); });
  const best = mxBest(legal, score);
  let policy = null;
  if (isNum(m.tau) && m.tau > 0 && best !== null) {
    const raised = legal.map((i) => Math.exp((score[i] - score[best]) / m.tau));
    const total = raised.reduce((sum, x) => sum + x, 0);
    policy = {};
    legal.forEach((i, at) => { policy[i] = raised[at] / total; });
  }
  return { top, opp, trec, reweighted, differs: Boolean(top) || reweighted, used: new Set(used), weight, legal, score, best, policy };
}

/** In words, which of their actions the what-if weighs and how. */
function mxScope(what) {
  const which = what.top ? (what.top === 1 ? "only their most likely action" : `only their ${what.top} most likely actions`) : "all their actions";
  const scaled = what.top > 1 ? ", scaled to add up to 100%" : "";
  return what.reweighted ? `${which}, their probabilities taken at temperature ${mxT(what.opp)} instead of the recorded ${mxT(what.trec)}${scaled}` : `${which}${scaled}`;
}

/** Each column from their side: value_j = −Σ_i probs[i] · cells[i][j] over our legal rows (what it brings them
    against our policy), mean_j = −(plain mean of the column), their best column and the one we think most likely. */
function mxForThem(m, legal, cols) {
  const value = {};
  const mean = {};
  cols.forEach((j) => {
    value[j] = -legal.reduce((sum, i) => sum + m.probs[i] * m.cells[i][j], 0);
    mean[j] = legal.length ? -legal.reduce((sum, i) => sum + m.cells[i][j], 0) / legal.length : 0;
  });
  return { value, mean, best: legal.length ? mxBest(cols, value) : null, likely: mxBest(cols, m.p_cols) };
}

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
    const whose = isScorer(m) ? "The scorer's value of this position (the worlds' weighted mean of their roots' values)" : "The network's value of this position";
    stats.push(mxStat("Win chance", pct(chance), `${whose} is ${signed(n.v, 2)} (+1 a win, −1 a loss): a win chance of about ${pct(chance)}`, chance, chance >= 0.5 ? "up" : "down"));
  }
  if (isNum(m?.mega_p)) stats.push(mxStat("They Mega", pct(m.mega_p), `The network's chance that they Mega Evolve this turn: ${pct(m.mega_p)}`, m.mega_p, "opp"));
  if (isNum(n.p) && !m) stats.push(mxStat("Confidence", pct(n.p), "Probability the network gave the action it chose"));
  const searched = mxSearchStat(m?.search);
  if (searched) stats.push(searched);
  const rule = mxChoiceStat(m?.choice);
  if (rule) stats.push(rule);
  const masked = (m?.masked || []).map((x, i) => (x ? `${m.row_labels[i]}: ${x[0]} (${x[1]})` : null)).filter(Boolean);
  if (masked.length) stats.push(mxStat("Rule masks", `${masked.length} row${masked.length > 1 ? "s" : ""}`, `The guard rules took these actions out before the network chose: ${masked.join(" · ")}`));
  if (isLook(m)) {
    stats.push(mxLookStat(m));
    if (isScorer(m)) stats.push(mxScorerStat(m.scorer || {}));
    const closed = m.rows.map((_, i) => (m.rule_closed?.[i] ? `${m.row_labels[i]}: ${m.closed_rule?.[i] || "a rule"}` : null)).filter(Boolean);
    if (closed.length) stats.push(mxStat("Rule masks", `${closed.length} closed`, `Rule masks closed these actions before lookahead searched: ${closed.join(" · ")}`));
  }
  if (isNum(n.ms)) stats.push(mxStat("Decided in", n.ms >= 1000 ? `${(n.ms / 1000).toFixed(1)} s` : `${n.ms.toFixed(0)} ms`, "Time the player took to decide"));
  (n.rest || []).filter((r) => r.key === "retry").forEach(() => stats.push(mxStat("Retry", "same turn", "The same turn was asked again (a re-read screen or a rejected tap): this decision replaced the earlier one")));
  return stats;
}

/** The line under the hero on an override, a masked network pick or a fallback: what happened and why. */
function mxBanner(decision) {
  const n = decision.notes || {};
  const m = n.matrix;
  const banner = el("mx-banner");
  const maskedPick = !n.override && !n.fallback && m && isNum(m.chosen) ? mxMasked(m, m.chosen) : null;
  const searched = !n.override && !n.fallback && !maskedPick && m?.search?.used && m.search.changed ? m.search : null;
  const ruled = !n.override && !n.fallback && !maskedPick && !searched && m?.choice?.changed ? m.choice : null;
  banner.hidden = !(n.override || n.fallback || maskedPick || searched || ruled);
  banner.className = `mx-banner${n.fallback ? " is-fallback" : " is-override"}`;
  if (searched) {
    const wanted = isNum(searched.model_pick) ? rowName(m, searched.model_pick) : "another action";
    const share = isNum(searched.pick) && searched.probs ? `${pct(searched.probs[searched.pick])} of its play, against ${pct(searched.probs[searched.model_pick] ?? 0)} for the network's` : "";
    banner.replaceChildren(node("b", "", "SEARCH"), node("strong", "", "changed the pick"), node("span", "", share), node("em", "", `network wanted ${wanted}`));
    tip(banner, `The search (${searched.sims} simulated lines over ${searched.worlds} guesses of their team) preferred the action played to the network's own first choice (${wanted})`);
    return;
  }
  if (ruled) {
    const wanted = isNum(ruled.model_pick) ? rowName(m, ruled.model_pick) : "another action";
    const over = ruled.top_theirs ? `their ${ruled.top_theirs} likeliest replies` : "all their replies";
    banner.replaceChildren(node("b", "", ruled.rule.toUpperCase()), node("strong", "", "changed the pick"), node("span", "", `over ${over}`), node("em", "", `network wanted ${wanted}`));
    tip(banner, `The ${ruled.rule} rule over ${over} preferred the action played to the network's own first choice (${wanted}), which has the best expected score`);
    return;
  }
  if (n.fallback) {
    const by = (n.rest || []).filter((r) => r.key === "fallback" || r.key === "fallback_rule").map((r) => r.value).join(" · ");
    banner.replaceChildren(node("b", "", "FALLBACK"), node("span", "", n.why || "the network did not decide; the fallback player did"), ...(by ? [node("em", "", `played by ${by}`)] : []));
    tip(banner, isLookRule(n.rule) ? "Lookahead's search failed for this decision: max damage answered, for the reason shown" : "The network did not decide this one: the fallback player did, for the reason shown");
  } else if (n.override) {
    const wanted = n.network ? orderLabel(n.network.kind, n.network.label) : "another action";
    banner.replaceChildren(node("b", "", "GUARD RULE"), node("strong", "", n.override), node("span", "", n.override_why || ""), node("em", "", `network wanted ${wanted}`));
    tip(banner, `The guard rule "${n.override}" replaced the network's action (${wanted}) with the one played`);
  } else if (maskedPick) {
    const wanted = n.network ? orderLabel(n.network.kind, n.network.label) : rowName(m, m.chosen);
    banner.replaceChildren(node("b", "", "RULE MASK"), node("strong", "", maskedPick[0]), node("span", "", maskedPick[1]), node("em", "", `network wanted ${wanted}`));
    tip(banner, `The guard rule "${maskedPick[0]}" masked the network's own first choice (${wanted}) before it chose; it chose among the rest`);
  }
}

/** The readout next to the control: the row with the highest SCORE, and whether the network chose another. */
function mxPickLine(m, g) {
  const line = el("mx-pick");
  const { what, ref, differs } = g;
  line.className = `mx-pick${differs ? " is-diff" : ""}`;
  if (what.best === null) return line.replaceChildren();
  const label = node("small"); // TOP 3 AT TRUST ×2 WOULD PICK: the settings are dropped when room is short
  if (differs) label.append(node("span", "mx-pick-what", `${whatName(what).toUpperCase()} `));
  label.append("WOULD PICK");
  const tail = differs ? `instead of ${rowName(m, ref)}` : ref === null ? "" : "same as the network";
  line.replaceChildren(label, node("b", "", rowName(m, what.best)), node("span", "", tail));
  const scope = mxScope(what);
  const verdict = differs ? `; the network chose ${rowName(m, ref)} (SCORE ${mxNum(what.score[ref] ?? 0)} here)` : ref === null ? "" : ", the action the network chose";
  const noTau = what.policy ? "" : " This record has no temperature, so the policy under this setting cannot be shown.";
  return tip(line, `Weighing ${scope}, the highest SCORE is ${rowName(m, what.best)} (${mxNum(what.score[what.best])})${verdict}.${noTau}`);
}

function mxColumn(m, j, order, top, what) {
  const used = what.used.has(j);
  const col = node("div", `mx-col is-${m.col_kind[j] === "switch" ? "switch" : "move"}${used ? "" : " is-off"}`);
  col.style.setProperty("--d", `${order * MX_T.col}ms`);
  const nums = node("span", "mx-cnums");
  nums.append(node("b", "mx-cnum", pct(m.p_cols[j])));
  const bars = node("span", "mx-cbars");
  const bar = node("span", "mx-cbar");
  const fill = node("i");
  fill.style.height = `${clamp01(m.p_cols[j] / top) * 100}%`;
  bar.append(fill);
  bars.append(bar);
  if (what.differs) { // the weight in use: its number and a thin bar next to the recorded ones
    nums.append(node("b", "mx-cnum alt", used ? pct(what.weight[j]) : "–"));
    const alt = node("span", "mx-calt");
    const altFill = node("i");
    altFill.style.height = `${clamp01((what.weight[j] ?? 0) / top) * 100}%`;
    alt.append(altFill);
    bars.append(alt);
  }
  const name = node("span", "mx-cname");
  const believed = Boolean(m.believed?.[j]);
  if (m.shown[j]) name.append(node("i", "dot-shown"));
  name.append(node("span", believed ? "is-believed" : "", m.col_labels[j]));
  col.append(nums, bars, name);
  const does = m.col_kind[j] === "switch" ? `They switch to ${m.col_labels[j]}` : `They use ${m.col_labels[j]}`;
  const counted = !what.differs ? "" : used ? ` · counts for ${pct(what.weight[j])} under ${whatName(what)}` : ` · left out under ${whatName(what)}`;
  return tip(col, `${does}: ${pct(m.p_cols[j])} likely${m.shown[j] ? " (a move they have already shown)" : believed ? " (not shown yet: the move the network believes they have)" : m.col_kind[j] === "switch" ? "" : " (not shown yet: the network expects it)"}${counted}`);
}

function mxCell(m, i, j, rank, rowOrder, what) {
  const v = m.cells[i][j];
  const used = what.used.has(j);
  const cell = node("span", `mx-cell${used ? "" : " is-off"}`);
  cell.tabIndex = -1;
  cell.setAttribute("role", "cell");
  if (!m.legal[i]) return cell;
  cell.textContent = mxNum(v);
  const a = Math.min(1, Math.abs(v) / MX.reach);
  if (Math.abs(v) > 0.03) {
    cell.classList.add(v > 0 ? "pos" : "neg");
    cell.style.setProperty("--a", `${Math.round((0.14 + 0.78 * a ** 0.85) * 100)}%`);
  }
  cell.style.setProperty("--d", `${MX_T.cells + rank * MX_T.rank + rowOrder * MX_T.row}ms`);
  const verdict = v > 0.03 ? "good for us" : v < -0.03 ? "bad for us" : "even";
  return tip(cell, `${m.row_labels[i]} against ${m.col_labels[j]}: ${signed(v, 2)} (${verdict}) · they do this ${pct(m.p_cols[j])} of the time${!what.differs ? "" : used ? ` · counts for ${pct(what.weight[j])} under ${whatName(what)}` : ` · left out under ${whatName(what)}`}`);
}

/** The row's SCORE: its cells weighed by the probabilities of their actions in use. */
function mxScore(m, i, rowOrder, what) {
  const cell = node("b", `mx-sc${i === what.best ? " is-best" : ""}`);
  cell.setAttribute("role", "cell");
  cell.style.setProperty("--d", `${MX_T.bars + rowOrder * MX_T.bar}ms`);
  if (!(i in what.score)) return cell;
  cell.textContent = mxNum(what.score[i]);
  const scope = what.differs ? ` (${mxScope(what)}: ${whatName(what)} is on)` : "";
  return tip(cell, `${m.row_labels[i]} ${mxNum(what.score[i])}: what this action is worth on average against what we expect them to do${scope}${i === what.best ? " · the highest score" : ""}`);
}

/** Our policy for the row: the network's own bar and number and, when the temperature is known, the policy the
    current "their actions considered" would give (a thin bar under it, and its number). */
function mxPolicy(m, i, rowOrder, g) {
  const { what, topRow } = g;
  const prob = node("span", "mx-rp");
  prob.style.setProperty("--d", `${MX_T.bars + rowOrder * MX_T.bar}ms`);
  const bars = node("span", "mx-rbars");
  const track = node("span", "mx-rbar");
  const fill = node("i");
  fill.style.width = `${clamp01(m.probs[i] / topRow) * 100}%`;
  track.append(fill);
  bars.append(track);
  prob.append(bars, node("b", "", m.legal[i] ? pct(m.probs[i]) : "–"));
  if (!what.policy) return m.legal[i] ? tip(prob, `${m.row_labels[i]}: our policy gives it ${pct(m.probs[i])}`) : prob;
  const would = what.policy[i];
  const alt = node("span", "mx-ralt");
  const altFill = node("i");
  altFill.style.width = `${clamp01((would ?? 0) / topRow) * 100}%`;
  alt.append(altFill);
  bars.append(alt);
  prob.append(node("b", "alt", isNum(would) ? pct(would) : ""));
  if (!isNum(would)) return prob;
  const how = what.differs
    ? `weighing ${mxScope(what)}, it would be ${pct(would)}`
    : `worked out again from the SCORE column it is ${pct(would)} (the network also caps an action at 99% and its figures are rounded)`;
  return tip(prob, `${m.row_labels[i]}: our policy gives it ${pct(m.probs[i])} · ${how} · softmax of SCORE ÷ ${m.tau.toFixed(2)}, the network's temperature`);
}

function mxRow(m, i, rowOrder, g, groupStart) {
  const kind = rowKind(i);
  const overridden = m.played !== m.chosen;
  const pick = g.differs && i === g.what.best;
  const masked = mxMasked(m, i);
  const row = node("div", `mx-row is-${kind}${m.legal[i] ? "" : " is-illegal"}${masked ? " is-masked" : ""}${i === m.played ? " is-played" : ""}${overridden && i === m.chosen ? " is-network" : ""}${pick ? " is-pick" : ""}${groupStart ? " is-group" : ""}`);
  row.setAttribute("role", "row");
  const label = node("span", "mx-rl");
  label.append(node("span", "nm", rowName(m, i)));
  if (pick && i !== m.played) label.append(node("span", "mx-tag is-pick", "would pick")); // the played row keeps its one tag
  if (overridden && i === m.chosen) label.append(node("span", "mx-tag is-net", "network"));
  if (overridden && i === m.played) label.append(node("span", "mx-tag", "played"));
  if (masked && !(overridden && i === m.chosen)) label.append(node("span", "mx-tag is-mask", "masked"));
  const why = masked ? ` · masked by the guard rule ${masked[0]}: ${masked[1]}` : "";
  tip(label, `${kind === "switch" ? `Switch to ${m.row_labels[i]}` : m.row_labels[i]}: ${m.legal[i] ? `our policy gives it ${pct(m.probs[i])}${why}` : m.rule_closed?.[i] ? "closed by a rule this turn (the same move or too many switches in a row)" : "not legal this turn"}${i === m.played ? " · the action played" : ""}${overridden && i === m.chosen ? (m.search?.used ? " · the network's own choice, before the search" : " · the network's choice, replaced by a guard rule") : ""}${pick ? ` · the highest SCORE under ${whatName(g.what)}: what we would pick` : ""}`);
  row.append(label);
  g.cols.forEach((j, at) => {
    if (at > 0 && m.col_kind[j] !== m.col_kind[g.cols[at - 1]]) row.append(node("span", "mx-div"));
    row.append(mxCell(m, i, j, g.ranks[j], rowOrder, g.what));
  });
  row.append(mxScore(m, i, rowOrder, g.what));
  if (m.search?.probs) row.append(mxSearchCell(m, i, rowOrder));
  row.append(mxPolicy(m, i, rowOrder, g));
  return row;
}

/** The row under the grid: each of their actions from their side, weighed by our policy. */
function mxFoot(m, g, rowOrder) {
  const { them, cols } = g;
  const row = node("div", "mx-row mx-foot");
  row.setAttribute("role", "row");
  row.style.setProperty("--d", `${MX_T.bars + rowOrder * MX_T.bar}ms`);
  const label = node("span", "mx-fl");
  label.append(tip(node("span", "side opp", "FOR THEM"), "How each of their actions turns out for them, on average over what we are likely to do (our policy): red is good for them. It does not depend on \"their actions considered\" or on the trust in the prediction."));
  if (them.best !== null) {
    const same = them.best === them.likely;
    const note = node("span", `mx-fnote ${same ? "is-same" : "is-diff"}`);
    note.append(node("b", "", same ? "=" : "≠"), node("span", "", "most likely"));
    label.append(tip(note, same
      ? `Their best action against our policy (${m.col_labels[them.best]}, ${mxNum(them.value[them.best])}) is also the one we think most likely (${pct(m.p_cols[them.likely])})`
      : `Their best action against our policy is ${m.col_labels[them.best]} (${mxNum(them.value[them.best])}), but the one we think most likely is ${m.col_labels[them.likely]} (${pct(m.p_cols[them.likely])}, ${mxNum(them.value[them.likely])} for them)`));
  }
  row.append(label);
  cols.forEach((j, at) => {
    if (at > 0 && m.col_kind[j] !== m.col_kind[cols[at - 1]]) row.append(node("span", "mx-div"));
    const v = them.value[j];
    const cell = node("b", `mx-fc${j === them.best ? " is-best" : ""}`);
    cell.setAttribute("role", "cell");
    if (them.best === null) return row.append(cell);
    cell.textContent = mxNum(v);
    if (v > 0.03) {
      cell.classList.add("pos");
      cell.style.setProperty("--a", `${Math.round((0.14 + 0.78 * Math.min(1, v / MX.reach) ** 0.85) * 100)}%`);
    }
    return row.append(tip(cell, `${m.col_labels[j]} ${mxNum(v)}: if they do this, how it turns out for them on average over what we are likely to do · plain average over our ${g.what.legal.length} legal actions: ${mxNum(them.mean[j])}${j === them.best ? " · their best action" : ""}${j === them.likely ? " · the one we think most likely" : ""}`));
  });
  row.append(node("span", "mx-sc"), ...(m.search?.probs ? [node("span", "mx-lk")] : []), node("span", "mx-rp"));
  return row;
}

/** The grid's column tracks: row label, their moves, a divider, their switches, the score, our probability bar. */
function mxTemplate(m, cols) {
  const moves = cols.filter((j) => m.col_kind[j] !== "switch").length;
  const switches = cols.length - moves;
  const parts = ["var(--mx-label)"];
  if (moves) parts.push(`repeat(${moves}, minmax(0, 1fr))`);
  if (moves && switches) parts.push("var(--mx-gap)");
  if (switches) parts.push(`repeat(${switches}, minmax(0, 1fr))`);
  parts.push("var(--mx-score)", ...(m.search?.probs ? ["var(--mx-look)"] : []), "var(--mx-prob)");
  return parts.join(" ");
}

/** The headings of the two columns after the grid: SCORE and our policy (with the key of its two bars). */
function mxTotalsHead(what, m) {
  const score = tip(node("span", "mx-shead", "SCORE"), `Each cell of the row times the probability of its column, added up over ${mxScope(what)}: what this action is worth on average against what we expect them to do. The highest is marked.`);
  const policy = node("span", "mx-phead");
  policy.append(node("span", "", "Our policy"));
  if (what.policy) {
    const key = node("span", "mx-pkey");
    const net = node("span");
    net.append(node("i", "k-net"), "network");
    const own = node("span");
    own.append(node("i", "k-alt"), `${topName(what.top)}${what.reweighted ? ` · ×${mxT(what.opp)}` : ""}`); // the names on the controls: All, Top 3 · ×2
    key.append(net, own);
    policy.append(key);
  }
  const alt = !what.policy ? "" : what.differs
    ? ` The thin bar and the second number: the policy it would have weighing ${mxScope(what)}.`
    : " The thin bar and the second number: the same policy worked out again from the SCORE column (it should match closely).";
  const heads = [score];
  if (m?.search?.probs) heads.push(tip(node("span", "mx-shead", "SEARCH"), "How often the search plays each of our actions at the root, averaged over its guesses of their hidden team. The action played is its highest."));
  const whose = m?.from_search ? "The search's strategy for each of our actions (the same numbers as the SEARCH column)" : "The probability the network gives each of our actions after weighing every column";
  return [...heads, tip(policy, `${whose}: the action played is outlined.${alt}`)];
}

function mxGrid(m) {
  if (isLook(m)) return mxLookGrid(m);
  const canSwitch = Boolean(m.search?.cells);
  el("mx-src").hidden = !canSwitch;
  el("mx-src-label").hidden = !canSwitch;
  el("mx-src").querySelectorAll("button").forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.src === (canSwitch ? mxSrc : "net"))));
  m = mxSource(m);
  const megaLegal = m.legal.slice(MX.megaAt, MX.switchAt).some(Boolean);
  const rows = m.rows.map((_, i) => i).filter((i) => m.rows[i] && (rowKind(i) !== "mega" || megaLegal));
  // A column they cannot take is not drawn: an empty slot, or a switch target that has fainted (col_legal from the
  // player; records without it: a switch slot the network gave exactly 0).
  const open = (j) => (Array.isArray(m.col_legal) ? m.col_legal[j] !== false : !(m.col_kind[j] === "switch" && m.p_cols[j] === 0));
  const cols = m.cols.map((_, j) => j).filter((j) => m.cols[j] && open(j));
  const ranks = {};
  [...cols].sort((a, b) => m.p_cols[b] - m.p_cols[a]).forEach((j, rank) => { ranks[j] = rank; });
  const what = mxWhatIf(m, cols, mxTop, mxOpp);
  mxPaintOpp(what.trec);
  const ref = m.chosen ?? m.played ?? null; // the network's own row
  const topRow = Math.max(0.4, ...rows.map((i) => m.probs[i]), ...Object.values(what.policy || {}));
  const g = { cols, ranks, what, ref, topRow, differs: ref !== null && what.best !== null && what.best !== ref, them: mxForThem(m, what.legal, cols) };
  const grid = el("mx-grid");
  grid.style.setProperty("--mx-cols", mxTemplate(m, cols));
  grid.dataset.rows = rows.length;
  grid.classList.toggle("has-alt", Boolean(what.policy));
  grid.classList.toggle("has-w", what.differs);
  const head = node("div", "mx-head");
  const corner = node("span", "mx-corner");
  corner.append(sideTag("opp", "THEIRS →"), sideTag("you", "OURS ↓"));
  head.append(corner);
  const topCol = Math.max(0.4, ...cols.map((j) => m.p_cols[j]), ...Object.values(what.weight));
  cols.forEach((j, at) => {
    if (at > 0 && m.col_kind[j] !== m.col_kind[cols[at - 1]]) head.append(node("span", "mx-div"));
    head.append(mxColumn(m, j, at, topCol, what));
  });
  head.append(...mxTotalsHead(what, m));
  const body = node("div", "mx-rows");
  rows.forEach((i, at) => body.append(mxRow(m, i, at, g, at > 0 && rowKind(i) !== rowKind(rows[at - 1]))));
  body.append(mxFoot(m, g, rows.length));
  grid.replaceChildren(head, body);
  mxPickLine(m, g);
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
    the top, and SCORE, its final score per action. No policy and no column weights: it has neither. */
function mxLookGrid(m) {
  el("mx-src").hidden = true;
  el("mx-src-label").hidden = true;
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
  grid.classList.remove("has-alt", "has-w");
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

/** In place of the grid when the decision has no matrix (a fallback, or a player that records none). */
function mxAlt(decision, legacy) {
  const n = decision.notes || {};
  const alt = el("mx-alt");
  const lead = node("p", "mx-alt-lead", legacy ? "This run's records carry no matrix." : n.fallback && isLookRule(n.rule)
    ? `No matrix: ${n.why || "lookahead's search failed"}; max damage answered.`
    : n.fallback
    ? "The fallback player decided this turn, so there is no matrix: the network gave no answer."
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
function mxPlay(overridden) {
  const tileEl = el("t-matrix");
  window.clearTimeout(mxTimer);
  tileEl.classList.remove("is-playing");
  const ring = MX_T.ring + (overridden ? MX_T.overrideGap : 0);
  tileEl.style.setProperty("--t-net", `${MX_T.ring}ms`);
  tileEl.style.setProperty("--t-ring", `${ring}ms`);
  tileEl.style.setProperty("--t-hero", `${ring + 60}ms`);
  void tileEl.offsetWidth; // restart
  tileEl.classList.add("is-playing");
  mxTimer = window.setTimeout(() => tileEl.classList.remove("is-playing"), MX_T.done + (overridden ? MX_T.overrideGap : 0));
}

function mxStop() {
  window.clearTimeout(mxTimer);
  el("t-matrix").classList.remove("is-playing");
}

function mxPaintTop() {
  el("mx-top").querySelectorAll("button").forEach((button) => button.setAttribute("aria-pressed", String(Number(button.dataset.top) === mxTop)));
}

/** The control of the trust in the prediction: the temperature in use (marked when it is the recorded one, purple
    when it is not), the steps left on each side, and the way back to "as recorded" once a step is held. */
function mxPaintOpp(trec = mxShown ? mxTrec(mxShown) : 1) {
  const now = mxOpp ?? trec;
  const used = `The recorded decision used ${mxT(trec)}.`;
  tip(el("mx-opp-label"), `Temperature on our prediction of their action. Higher = hedge against their less likely actions; lower = trust the favourite more. ${used}`);
  const shown = el("mx-opp-now");
  shown.className = `mx-opp-now ${now === trec ? "is-rec" : "is-alt"}`;
  shown.replaceChildren(node("b", "", `×${mxT(now)}`), ...(now === trec ? [node("small", "", "recorded")] : []));
  tip(shown, now === trec
    ? `Their probabilities at temperature ${mxT(now)}, the one the recorded decision used: nothing changes${mxOpp === null ? "" : " (this step is held for every decision)"}`
    : `Their probabilities at temperature ${mxT(now)}: ${now > trec ? "flatter, a hedge against their less likely actions" : "sharper, more trust in the favourite"}. ${used}`);
  el("mx-opp").querySelectorAll("button[data-step]").forEach((button) => {
    const way = Number(button.dataset.step);
    if (way) button.disabled = !MX_OPPS.some((t) => (way < 0 ? t < now : t > now));
    else button.hidden = mxOpp === null;
  });
}

/** One step of the temperature down (−1) or up (+1) from the one in use, or back to "as recorded" (0). */
function mxStepOpp(way) {
  if (!way) return mxSetOpp(null);
  const now = mxOpp ?? (mxShown ? mxTrec(mxShown) : 1);
  const next = way < 0 ? MX_OPPS.filter((t) => t < now).pop() : MX_OPPS.find((t) => t > now);
  return next === undefined ? undefined : mxSetOpp(next);
}

/** The matrix on screen drawn again after a control changed. It is not a new decision, so nothing plays again
    (an animation still running is cut short). */
function mxRedraw() {
  if (!mxShown) return;
  mxStop();
  mxGrid(mxShown);
  armTips();
}

/** A new choice of "their actions considered": remembered, and the matrix is drawn again at once. */
function mxSetTop(top) {
  if (!MX_TOPS.includes(top) || top === mxTop) return;
  mxTop = top;
  try { localStorage.setItem(MX_TOP_KEY, String(top)); } catch (e) { /* storage blocked: the choice lasts this visit */ }
  mxPaintTop();
  mxRedraw();
}

/** A new choice of the trust in the prediction (null: as recorded): remembered, and the matrix is drawn again. */
function mxSetOpp(opp) {
  if ((opp !== null && !MX_OPPS.includes(opp)) || opp === mxOpp) return;
  mxOpp = opp;
  try {
    if (opp === null) localStorage.removeItem(MX_OPP_KEY);
    else localStorage.setItem(MX_OPP_KEY, String(opp));
  } catch (e) { /* storage blocked: the choice lasts this visit */ }
  mxPaintOpp();
  mxRedraw();
}

/** How the lineup was chosen when the preview played games out (preview: playout): the games, the finalists with
    their wins, and whether the robust pick was kept; or why it fell back to the robust pick. */
function mxPlayoutLine(preview) {
  const rest = Object.fromEntries((preview?.notes?.rest || []).map((r) => [r.key, r.value]));
  if (rest.preview !== "playout") return "";
  if (rest.playout_fallback) return ` Playout preview: fell back to the robust pick (${rest.playout_fallback}).`;
  const stopped = rest.playout_stop && rest.playout_stop !== "done" ? `, stopped: ${rest.playout_stop}` : "";
  const kept = String(rest.playout_changed) === "true" ? `replaced the robust pick ${rest.playout_robust}` : "the robust pick was kept";
  return ` Playout preview: ${rest.playout_done} games in ${rest.playout_s} s${stopped}; finalists ${rest.playout_finalists}; ${kept}.`;
}

function renderMatrix(state, isPinned) {
  const decision = state.decision;
  const picked = state.preview?.names?.length ? `Team picked: ${state.preview.names.join(", ")}.${mxPlayoutLine(state.preview)} The matrix appears with the first decision of the battle.` : null;
  const waiting = picked || (state.battle ? "Waiting for this battle's first decision" : "Waiting for the first decision");
  tile("t-matrix", Boolean(decision), waiting, "mx-empty");
  const shownMatrix = decision?.notes?.matrix;
  el("mx-legend").hidden = !shownMatrix;
  el("mx-key-believed").hidden = !shownMatrix?.believed?.some(Boolean);
  el("mx-key-believed-what").textContent = isLook(shownMatrix) ? "not shown: held in some of lookahead's worlds" : "not shown: the network's belief";
  el("mx-key-share").hidden = !isLook(shownMatrix);
  el("mx-key-cells").hidden = !isLook(shownMatrix);
  el("mx-key-share-what").textContent = isScorer(shownMatrix) ? "worlds that hold the reply · N% over it: their odds by the scorer" : "share of lookahead's worlds that hold the reply, not a chance they play it";
  el("mx-key-cells").textContent = isScorer(shownMatrix) ? `cells and SCORE: expected result, ${scaleWords(shownMatrix)} · SCORE weighs their odds and their best reply` : "cells: the first turn only · SCORE: the whole search, so they can differ in sign";
  tip(el("mx-legend"), isScorer(shownMatrix)
    ? "Each cell: the scorer's expected result of our action (row) against their reply (column), played on to our next turn, between a lost and a won game. The number over a column is their odds by the scorer. Hover a cell for the number."
    : isLook(shownMatrix)
    ? "Each cell: lookahead's one-turn score of our action (row) against their reply (column), a reward sum coloured against the largest number in this matrix. Not a win chance. Hover a cell for the number."
    : "Each cell: how good our action (row) is if they answer with that action (column). Hover a cell for the number.");
  el("mx-what").hidden = !shownMatrix || isLook(shownMatrix);
  if (!decision) {
    el("mx-meta").textContent = "";
    el("mx-badge").replaceChildren();
    el("mx-worlds").hidden = true;
    drawn.matrix = null;
    mxShown = null;
    return;
  }
  const key = `${state.battle?.index}:${decision.sequence}`;
  const fresh = !mxSeen.has(key);
  mxSeen.add(key);
  // The timing and the timestamp are left out: they arrive after the decision and must not redraw it mid-animation.
  if (!changed("matrix", [key, decision.notes, decision.order, decision.label, decision.kind, decision.turn, decision.degrade, decision.legal, state.active?.name, state.legacy])) return;
  const n = decision.notes || {};
  const m = n.matrix;
  mxShown = m || null;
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
  if (m) mxGrid(m);
  else mxAlt(decision, Boolean(state.legacy));
  renderWorlds(m);
  if (fresh && !isPinned) mxPlay(Boolean(m) && m.played !== m.chosen);
  else mxStop();
}

document.addEventListener("DOMContentLoaded", () => {
  mxPaintTop();
  el("mx-top").addEventListener("click", (event) => {
    const button = event.target.closest("button[data-top]");
    if (button) mxSetTop(Number(button.dataset.top));
  });
  el("mx-src").addEventListener("click", (event) => {
    const button = event.target.closest("button[data-src]");
    if (!button) return;
    mxSrc = button.dataset.src;
    mxRedraw();
  });
  mxPaintOpp();
  el("mx-opp").addEventListener("click", (event) => {
    const button = event.target.closest("button[data-step]");
    if (button && !button.disabled) mxStepOpp(Number(button.dataset.step));
  });
});

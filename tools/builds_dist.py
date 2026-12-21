"""The sweep's shared no-evidence distributions with the search's worlds taken out of their support.

A distributions file (output/builds_sweep/reviewed/<label>/distributions.json) gives each species its builds with
shares, the parts' sources, what our battles observed (`observed`) and three item tables (`data_items`: world, pool,
championsbattledata). `cleaned()` is applied where the file is read (tools/builds_autoreview.py):

- **Items.** A build's share is rescaled so the species' item shares follow what was seen, not what the search
  sampled: the reference table (championsbattledata's singles usage, else CG's pool) corrected by our own
  determinations of each item (seen n times, ruled out r times: n / (n + r), weighted by how many there are). The
  world table gets no weight. Why (20 Dec 2026): the search draws its worlds from the table our own exports fill, so
  an item taken from a world comes back as its own support. Miracle Seed Rillaboom was 13% of Champions Gym's
  original pool and 5% of singles usage; through "world's top item" it reached 26% of our shared builds and 136
  exported builds.
- **Abilities.** A build whose ability was only a world's takes the species' most-seen ability in our battles, else
  the pool's most common one. An ability we saw (ladder, confirmed) or read from usage data (web) is left alone.

A species with no reference table and no determination is left as written: a world is then the only thing known.
"""

from __future__ import annotations

from collections import Counter

import json
from functools import cache

from builds_common import ROOT, to_id

OWNER_FACTS = ROOT / "assets" / "sets" / "build_facts_owner.json"


@cache
def owner_facts() -> dict[tuple[str, str], set[str]]:
    """(species id, part) -> the values the owner has said are real (assets/sets/build_facts_owner.json)."""
    out: dict[tuple[str, str], set[str]] = {}
    if OWNER_FACTS.is_file():
        for f in json.loads(OWNER_FACTS.read_text(encoding="utf-8")).get("facts") or []:
            out.setdefault((to_id(f["species"]), f["part"]), set()).add(to_id(f["value"]))
    return out

OBSERVED_WEIGHT = 10  # determinations of an item (seen + ruled out) at which ours weigh as much as the reference
MIN_DETERMINED = 5  # fewer than this say nothing about an item's share
MIN_COVERED = 0.3  # the share of the target the species' builds must hold for a rescale to mean anything
OWN = ("confirmed", "ladder")  # a part seen in our own battles
SHARE_DIGITS = 3


def owner_item_shares() -> dict[str, dict]:
    """Species id -> the owner's item split (assets/sets/build_facts_owner.json, item_shares)."""
    if not OWNER_FACTS.exists():
        return {}
    table = json.loads(OWNER_FACTS.read_text(encoding="utf-8")).get("item_shares") or {}
    return {to_id(k): v for k, v in table.items()}


def owner_split(sid: str, base: dict[str, float], given: dict[str, float] | None = None) -> dict[str, float]:
    """`base` (item id -> share) with the owner's word applied: `shares` (or `start`, the split of a species that
    follows its reveals; `given` replaces either with a split computed from them) are taken as given ('other' is
    spread over the unnamed items in base's proportions), `raise` lifts an item to at least that share, `never`
    removes items."""
    said = owner_item_shares().get(sid) or {}
    split = given if given is not None else said.get("shares") or said.get("start") or {}
    out = {k: v for k, v in base.items() if k not in {to_id(x) for x in said.get("never") or ()}}
    fixed = {to_id(k): float(v) for k, v in split.items() if k != "other"}
    for item, floor in (said.get("raise") or {}).items():
        if out.get(to_id(item), 0.0) < float(floor):
            fixed[to_id(item)] = float(floor)
    if not fixed:
        total = sum(out.values())
        return {k: v / total for k, v in out.items()} if total > 0 else {}
    rest = {k: v for k, v in out.items() if k not in fixed}
    left = float(split.get("other", 0.0)) if split else 1.0 - sum(fixed.values())
    scale = left / sum(rest.values()) if rest and left > 0 else 0.0
    out = {**{k: v * scale for k, v in rest.items()}, **fixed}
    total = sum(out.values())
    return {k: v / total for k, v in out.items() if v > 0}


def _norm(table: dict | None) -> dict[str, float]:
    out: Counter = Counter()
    for name, share in (table or {}).items():
        out[to_id(name)] += float(share or 0.0)
    total = sum(out.values())
    return {k: v / total for k, v in out.items()} if total > 0 else {}


def item_targets(entry: dict) -> dict[str, float]:
    """Item id -> share: base_targets with the owner's split applied. Empty when there is nothing to go on."""
    out = base_targets(entry)
    sid = to_id(entry.get("species") or ((entry.get("builds") or [{}])[0].get("species") or ""))
    said = owner_item_shares().get(sid) or {}
    # a `raise` needs something to raise against: with no reference and no sighting the record is left as written
    return owner_split(sid, out) if said.get("shares") or said.get("start") or (out and said) else out


def base_targets(entry: dict) -> dict[str, float]:
    """Item id -> share, from the reference table and our own determinations; never from the world table. Empty when
    neither exists."""
    data = entry.get("data_items") or {}
    reference = _norm(data.get("championsbattledata")) or _norm(data.get("pool"))
    observed = entry.get("observed") or {}
    seen = Counter({to_id(k): int(v) for k, v in (observed.get("items") or {}).items()})
    ruled = Counter({to_id(k): int(v) for k, v in (observed.get("items_ruled_out") or {}).items()})
    out: dict[str, float] = {}
    for item in set(reference) | set(seen):
        ref = reference.get(item, 0.0)
        n = seen[item] + ruled[item]
        if n >= MIN_DETERMINED or (seen[item] and not reference):
            w = n / (n + OBSERVED_WEIGHT) if reference else 1.0
            out[item] = w * seen[item] / max(1, n) + (1 - w) * ref
        else:
            # too few determinations to correct the reference; an item we saw is never left at zero
            out[item] = max(ref, 0.02) if seen[item] else ref
    total = sum(out.values())
    return {k: v / total for k, v in out.items() if v > 0} if total > 0 else {}


def _same(b: dict) -> tuple:
    return (to_id(b["item"]), to_id(b["ability"]), to_id(b["nature"]), tuple(sorted(to_id(m) for m in b["moves"])),
            tuple(sorted((b.get("points") or {}).items())))  # fmt: skip


def _shares(builds: list[dict]) -> list[dict]:
    total = sum(b["share"] for b in builds)
    if total <= 0:
        return builds
    out = [{**b, "share": round(b["share"] / total, SHARE_DIGITS)} for b in builds]
    out.sort(key=lambda b: -b["share"])
    out[0]["share"] = round(1 - sum(b["share"] for b in out[1:]), SHARE_DIGITS)
    return [b for b in out if b["share"] > 0]


def rebalance_items(entry: dict) -> tuple[dict, str | None]:
    """(the entry with its builds' shares following item_targets, a note) or (the entry unchanged, None)."""
    builds = entry.get("builds") or []
    target = item_targets(entry)
    if not builds or not target:
        return entry, None
    now: Counter = Counter()
    for b in builds:
        now[to_id(b["item"])] += float(b["share"])
    covered = sum(share for item, share in target.items() if now[item] > 0)
    if covered < MIN_COVERED:
        return entry, None  # the builds hold too little of what was seen: nothing to scale them to
    out, moved = [], []
    real = owner_facts().get((to_id(entry.get("species") or builds[0].get("species")), "item"), set())
    for b in builds:
        item = to_id(b["item"])
        # a build whose own item was seen in battle keeps at least its place even where the tables lack the item
        want = target.get(item, now[item] if (b.get("source") or {}).get("item") in OWN else 0.0)
        if item in real:
            want = max(want, now[item])  # the owner said this item is real: its share is never lowered
        out.append({**b, "share": float(b["share"]) * want / now[item]})
    fixed = sum(float(b["share"]) for b in builds if to_id(b["item"]) in real)
    free = sum(b["share"] for b in out if to_id(b["item"]) not in real)
    if real and fixed and free > 0:  # the owner's items keep their share exactly; the others share the rest
        out = [b if to_id(b["item"]) in real else {**b, "share": b["share"] * (1 - fixed) / free} for b in out]
        out = [{**b, "share": float(o["share"])} if to_id(b["item"]) in real else b
               for b, o in zip(out, builds, strict=True)]  # fmt: skip
    out = _shares(out)
    after: Counter = Counter()
    for b in out:
        after[to_id(b["item"])] += b["share"]
    for item in sorted(now, key=lambda i: -abs(after[i] - now[i])):
        if abs(after[item] - now[item]) >= 0.05:
            moved.append(f"{item} {now[item]:.0%} -> {after[item]:.0%}")
    return {**entry, "builds": out}, ("items by usage and our determinations, no world: " + ", ".join(moved)) if moved else None


MIN_SEEN_ABILITY = 5  # sightings before our most-seen ability outranks the pool's most common one


def ability_choices(entry: dict, pool: list[tuple[dict, float]] | None = None) -> tuple[dict[str, int], str | None]:
    """(ability id -> times our battles showed it, the pool's most common ability). Our counts lean to abilities
    that announce themselves (Inner Focus, Intimidate); a silent one (Multiscale) is never counted, so a low count
    proves nothing against the pool's."""
    seen = {to_id(k): int(v) for k, v in ((entry.get("observed") or {}).get("abilities") or {}).items()}
    held: Counter = Counter()
    for b, n in pool or []:
        held[b["ability"]] += n
    total = sum(held.values())
    POOL_SHARES.clear()
    POOL_SHARES.update({to_id(a): n / total for a, n in held.items()} if total else {})
    return seen, (max(sorted(held), key=lambda a: held[a]) if held else None)


POOL_SHARES: dict[str, float] = {}  # the last ability_choices call's pool shares per ability id
COMMON_IN_POOL = 0.10  # an ability on this share of the pool's builds is not a rare one
MAJOR_SHARE = 0.30  # nor is one holding this share of the species' shared builds (Thick Fat Mamoswine, 54%)


def fill_abilities(entry: dict, pool: list[tuple[dict, float]] | None = None) -> tuple[dict, int]:
    """(the entry with its world-only abilities settled, how many builds changed ability). An ability only a sampled
    world supplied stays when our battles showed it or the pool holds it often (COMMON_IN_POOL); otherwise it becomes our
    most-seen ability (seen MIN_SEEN_ABILITY times or more), else the pool's most common. Builds that become the
    same build are merged."""
    if not entry.get("builds"):
        return entry, 0
    seen, pool_top = ability_choices(entry, pool)
    names = {to_id(k): k for k in ((entry.get("observed") or {}).get("abilities") or {})}
    best = max(sorted(seen), key=lambda a: seen[a]) if seen else None
    changed, merged = 0, {}
    by_ability: Counter = Counter()
    for b in entry["builds"]:
        by_ability[to_id(b["ability"])] += float(b["share"])
    kept_abilities = owner_facts().get((to_id(entry["builds"][0].get("species")), "ability"), set())
    for b in entry["builds"]:
        src = b.get("source") or {}
        if src.get("ability") == "world":
            aid = to_id(b["ability"])
            if aid in seen or aid in kept_abilities:
                b = {**b, "source": {**src, "ability": "ladder"}}
            elif pool_top and (aid == to_id(pool_top) or POOL_SHARES.get(aid, 0.0) >= COMMON_IN_POOL):
                b = {**b, "source": {**src, "ability": "pool"}}
            elif by_ability[aid] >= MAJOR_SHARE:
                pass  # a large part of the species' builds is not "a rarer one": left as written for a reviewer
            else:
                if best and seen[best] >= MIN_SEEN_ABILITY:
                    name, source = names[best], "ladder"
                elif pool_top:
                    name, source = pool_top, "pool"
                elif best:
                    name, source = names[best], "ladder"
                else:
                    name, source = b["ability"], "world"  # nothing else is known
                if to_id(name) != aid:
                    changed += 1
                    b = {**b, "ability": name,
                         "reason": f"{b.get('reason') or ''} Ability: {name} ({source}), not {b['ability']}, which "
                                   "only a sampled world held.".strip()}  # fmt: skip
                b = {**b, "source": {**src, "ability": source}}
        key = _same(b)
        if key in merged:
            merged[key] = {**merged[key], "share": merged[key]["share"] + b["share"]}
        else:
            merged[key] = b
    return {**entry, "builds": list(merged.values())}, changed


def cleaned(entry: dict, pool: list[tuple[dict, float]] | None = None) -> tuple[dict, list[str]]:
    """(the entry as the review uses it, what was changed)."""
    notes = []
    entry, changed = fill_abilities(entry, pool)
    if changed:
        notes.append(f"{changed} world-only abilities replaced")
    entry, note = rebalance_items(entry)
    if note:
        notes.append(note)
    return entry, notes


def cleaned_all(species: dict, pool_by_id: dict | None = None) -> tuple[dict, dict[str, list[str]]]:
    """Every species' entry cleaned: (the distributions, the notes per species that changed)."""
    out, notes = {}, {}
    for name, entry in species.items():
        out[name], said = cleaned(entry, (pool_by_id or {}).get(to_id(name)))
        if said:
            notes[name] = said
    return out, notes

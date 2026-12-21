"""Re-item the store's records by what nobody saw: the owner's item splits, implausible guessed items and abilities,
and Choice items or Assault Vest beside a status move. Used by `builds_store.py reitem` (dry run unless --apply).

What may change (20 Dec 2026, after a first re-apply that overwrote real sets from usage data):
- never a part the battle confirmed, and never a value our own battles revealed on 10% or more of the species'
  reveals of that part (Weakness Policy Dragonite, Sitrus Berry Garchomp, Battle Bond Greninja stay);
- "owner": a species the owner gave an item split for (assets/sets/build_facts_owner.json): its unseen items are set
  so the species' shares over its records match the split; confirmed items stay and count toward it;
- "implausible": an unseen item under 10% of both our reveals and the cleaned distribution's target, or one a
  sampled world or a reviewer supplied that no battle ever showed on the species and the target holds under 20%;
  the replacement is drawn toward the target's shares over the species' records, never "the most common", never a
  Mega stone;
- "ability": an unseen ability under 10% of both our reveals and the species' shared builds takes the shared
  builds' top ability;
- "status": a status move SHOWN in battle is real (owner, 20 Dec 2026) and is never replaced to keep an item. On a
  species whose split names a `status_move_item` (Focus Sash Basculegion, Light Clay Regieleki) a build that showed
  a status move takes that item and stands outside the split, which is then met over the others;
- "guessed-status": on a species the owner gave a split for, a status move that was only guessed (not among the
  battle's confirmed moves) gives way to the split: under a Choice item or Assault Vest it is replaced by the
  species' most-revealed attacking move the set does not hold, so the species lands on the split overall;
- "fallback": a build that can hold none of its split's items (a teammate holds them, the battle ruled them out, or
  they are Choice items or Assault Vest beside its status move) takes the owner's `fallback` items in order, then
  the heaviest plausible other item;
- a Choice item or Assault Vest (hidden: it never shows in battle) is not called implausible on a species the owner
  has said nothing about: it stays, and HIDDEN lists it for the owner's short list of the sweep;
- "coherence": an unconfirmed Choice item or Assault Vest beside a status move takes the split's heaviest item that
  is neither, then the next plausible item of the target. No move is replaced.
A species that `follow`s its reveals takes its split from them: "reveals of the last N days of data" (or "recent
reveals", 7 days) when that window holds 15 or more item reveals, else the owner's `start`; plain "reveals" from all
of them, where Choice items and Assault Vest get no share unless the owner's `plus` lists them (a `plus` item keeps
the share it has now, at most 15% of the species; `only` keeps just the named revealed items). A species the owner
only `confirm`ed keeps its hidden items, and takes no item change at all when the general rules would move any
item's share over the species by more than 3 points (Dragonite: "leave it as it is"). Mega stones are never assigned: on an owner-split species the other
items share what the assumed Megas leave, in the split's proportions.
A build CG refuses after its change is left as it was."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
import re
from datetime import date, timedelta

import builds_autoreview as auto
import builds_dist
from builds_common import ONE_MOVE, legal, normalize, to_id

PLAUSIBLE = 0.10  # a value on this share of our reveals, or of the target, is not touched
UNSHOWN_TARGET = 0.20  # a world's or reviewer's item no battle showed stands only above this share of the target
MIN_REVEALS = 8  # fewer reveals of a part than this say nothing about a value's share
MIN_RECENT = 15  # item reveals in the window before a species that follows its recent reveals leaves its `start`
RECENT_DAYS = 7
RULES = ("owner", "status", "guessed-status", "fallback", "implausible", "ability", "coherence")
PLUS_CAP = 0.15  # the most a hidden item the owner allows beside the reveals may hold
CONFIRM_SHIFT = 0.03  # a species the owner only confirmed takes no item change that moves a share by more
HIDDEN: Counter = Counter()  # the last reapply's (species, Choice item or Assault Vest) held back for the owner, by weight
TARGETS: dict[str, dict] = {}  # the last reapply's split and goal (item id -> share of the species) per owner species
HELD: list[dict] = []  # the last reapply's unconfirmed builds of owner-split species: item id, share, the split items it cannot hold
FIXED: dict[str, dict] = {}  # the last reapply's confirmed weight per item, forced units and weights, per owner species
RESIDUAL: list[dict] = []  # the last reapply's builds of owner-split species left outside their split, each with why


SPEED_ITEMS = frozenset({"choicescarf", "ironball", "laggingtail"})  # items that move the speed a battle bounded
ZERO_WEIGHT = 1e-3  # a record CG's table never reads still takes a sensible item, without moving the split


def cg_weights(doc: dict, records: dict) -> dict[str, float]:
    """Record key -> what one unit of its builds' share weighs in Champions Gym's table. seen_teams_o.json takes a
    member's builds from the records that brought it (all of the team's when none did), averaged, and CG counts the
    member (1 + 5 x the times it was brought): a record that brought it counts six times one that did not, and a
    record left out of the member's builds counts nothing. `doc`: teams_md.json's content."""
    out: dict[str, float] = {}
    for team in doc.get("teams") or []:
        for slot, m in enumerate(team["members"]):
            keys = [k for k in m["records"] if k in records]
            source = [k for k in keys if records[k].get("brought")] or keys
            brought = sum(1 for b in team["battles"] if slot in (b.get("brought") or []))
            for k in keys:
                out[k] = (1 + 5 * brought) / len(source) if k in source else 0.0
    return out


def reveals(records: dict) -> dict[str, dict[str, Counter]]:
    """Species id -> {"item", "ability", "move"} -> what brought members really showed, by count."""
    out: dict[str, dict[str, Counter]] = defaultdict(lambda: {"item": Counter(), "ability": Counter(), "move": Counter()})
    for rec in records.values():
        if not rec.get("brought"):
            continue
        c, r = rec.get("confirmed") or {}, out[to_id(rec["species"])]
        if c.get("item"):
            r["item"][to_id(c["item"])] += 1
        elif c.get("mega"):
            r["item"]["(mega)"] += 1
        if c.get("ability"):
            r["ability"][to_id(c["ability"])] += 1
        for m in c.get("moves") or []:
            r["move"][m] += 1
    return out


def recent_reveals(records: dict, days: int = RECENT_DAYS) -> dict[str, Counter]:
    """Species id -> the items brought members showed in the last `days` days the records cover."""
    dates = sorted({r["date"] for r in records.values() if r.get("date")})
    out: dict[str, Counter] = defaultdict(Counter)
    if not dates:
        return out
    since = (date.fromisoformat(dates[-1]) - timedelta(days=days - 1)).isoformat() if days > 0 else ""
    for rec in records.values():
        item = (rec.get("confirmed") or {}).get("item")
        if rec.get("brought") and item and (rec.get("date") or "") >= since:
            out[to_id(rec["species"])][to_id(item)] += 1
    return out


def follow_window(said: dict) -> int | None:
    """Days of reveals a species follows: None when it follows none, 0 for all of them."""
    how = str(said.get("follow") or "")
    if how == "recent reveals":
        return RECENT_DAYS
    days = re.search(r"last (\d+) days", how)
    if days:
        return int(days[1])
    return 0 if how.startswith("reveals") else None


def followed(said: dict, shown: Counter, now: dict[str, float] | None = None) -> dict[str, float] | None:
    """The split of a species that follows its reveals: `shown` (the window's item reveals, Mega stones left out)
    by share, beside the start's 'other' and the owner's `plus` items at the share they hold `now` (capped). None
    when it follows none or the window holds too few (a window of days: MIN_RECENT; all reveals: one)."""
    window = follow_window(said)
    if window is None:
        return None
    plus = {to_id(x): min(PLUS_CAP, (now or {}).get(to_id(x), 0.0)) for x in said.get("plus") or []}
    only = {to_id(x) for x in said.get("only") or []}
    counts = Counter({k: v for k, v in shown.items() if k not in plus and (not only or k in only)})
    total = sum(counts.values())
    if total < (MIN_RECENT if window else 1):
        return None
    other = float((said.get("start") or {}).get("other", 0.0))
    left = max(0.0, 1.0 - other - sum(plus.values()))
    return {**{k: left * v / total for k, v in counts.items()}, **{k: v for k, v in plus.items() if v > 0}, "other": other}


def share_of(counts: Counter, key: str) -> float:
    total = sum(counts.values())
    return counts[key] / total if total else 0.0


def implausible(item: str, source: str | None, shown: Counter, target: dict[str, float]) -> bool:
    """An unseen item the record should not keep (see the module's rules). `shown`: the species' item reveals."""
    if sum(shown.values()) >= MIN_REVEALS and share_of(shown, item) >= PLAUSIBLE:
        return False
    if shown[item] and sum(shown.values()) < MIN_REVEALS:
        return False  # seen, on too few reveals to call it rare
    t = target.get(item, 0.0)
    if t < PLAUSIBLE:
        return True
    return not shown[item] and source in ("world", "authored") and t < UNSHOWN_TARGET


def allocate(units: list[tuple[str, float, str]], fixed: dict[str, float], target: dict[str, float],
             fits: Callable[[str, str], bool], movable: Callable[[str, str], bool]) -> dict[str, str]:  # fmt: skip
    """unit id -> its item, so the shares over all units approach `target`. `units`: (id, weight, current item) in a
    fixed order; `fixed`: weight per item held by parts that cannot move (confirmed). A unit keeps its item while
    that item is under its quota or it is not `movable`; else it takes the fitting item furthest under quota. With
    every quota full it takes the fitting target item least over its quota when its own item does not fit or is
    outside the target, so no single item takes all the overflow."""
    total = sum(w for _, w, _ in units) + sum(fixed.values())
    left = {item: share * total - fixed.get(item, 0.0) for item, share in target.items()}
    out: dict[str, str] = {}
    moving = []
    for uid, w, item in units:
        if not movable(uid, item):
            left[item] = left.get(item, 0.0) - w
            out[uid] = item
        else:
            moving.append((uid, w, item))
    later = []
    for uid, w, item in moving:  # first those that may stay where they are
        if left.get(item, 0.0) >= w / 2 and fits(uid, item):
            left[item] -= w
            out[uid] = item
        else:
            later.append((uid, w, item))
    for uid, w, item in later:
        choice = item
        open_ = sorted(((v, k) for k, v in left.items() if v > 0 and k != item and fits(uid, k)), key=lambda p: (-p[0], p[1]))
        if open_:
            choice = open_[0][1]
        else:
            over = sorted(((v / max(target.get(k, 0.0), 1e-9), k) for k, v in left.items()
                           if k != item and k in target and fits(uid, k)), key=lambda p: (-p[0], p[1]))  # fmt: skip
            if over and (not fits(uid, item) or item not in target):
                choice = over[0][1]
        left[choice] = left.get(choice, 0.0) - w
        out[uid] = choice
    return out


def _item_name(iid: str, names: dict[str, str]) -> str:
    return names.get(iid, iid)


def reapply(records: dict, cards: dict, dist: dict, lex, dex, pool: dict | None = None,
            weights: dict[str, float] | None = None) -> tuple[dict[str, list[dict]], list[dict]]:  # fmt: skip
    """(record key -> its new builds, for the records that change; the changes, one per build part). RESIDUAL then
    lists the builds of owner-split species left outside their split, each with why. `weights` (cg_weights): the
    splits are met in Champions Gym's weighting, not per record (20 Dec 2026: splits met per record came out 10 to
    20 points off in CG's table, where a brought member counts six times an unbrought one)."""

    def wt(key: str) -> float:
        return max(weights.get(key, 1.0), ZERO_WEIGHT) if weights is not None else 1.0

    cleaned, _ = builds_dist.cleaned_all(dist, pool)
    seen = reveals(records)
    owner = builds_dist.owner_item_shares()
    windows = {d: recent_reveals(records, d) for d in {follow_window(v) for v in owner.values()} - {None}}
    RESIDUAL.clear()
    FIXED.clear()
    HELD.clear()
    TARGETS.clear()
    HIDDEN.clear()
    shown_names: dict[str, str] = {}
    by_species: dict[str, list[str]] = defaultdict(list)
    for key in sorted(records):
        item = (records[key].get("confirmed") or {}).get("item")
        if item:
            shown_names[to_id(item)] = item
        if records[key].get("builds"):
            by_species[to_id(records[key]["species"])].append(key)
    new: dict[str, list[dict]] = {}
    changes: list[dict] = []
    stones = auto.STONES.setdefault("table", auto.stone_table(lex))
    for sid, keys in by_species.items():
        name = records[keys[0]]["species"]
        entry = cleaned.get(name) or cleaned.get(lex.species_name(sid) or "") or {}
        raw = dist.get(name) or dist.get(lex.species_name(sid) or "") or {}
        held = Counter()
        for b in entry.get("builds") or []:
            held[to_id(b["item"])] += float(b["share"])
        # every item the species' tables name: the cleaning drops the builds of an item the owner's split leaves out
        names = {to_id(k): k for table in (raw.get("data_items") or {}).values() for k in table or {}}
        names.update({to_id(b["item"]): b["item"] for b in [*(raw.get("builds") or []), *(entry.get("builds") or [])]})
        said = owner.get(sid) or {}
        mine = {to_id(x) for x in stones.get(lex.base(sid)) or []}
        window = follow_window(said)
        plus_ids = {to_id(x) for x in said.get("plus") or []}
        in_window = Counter({k: v for k, v in (windows.get(window) or {}).get(sid, Counter()).items()
                             if k not in mine and (window or k not in auto.NO_STATUS or k in plus_ids)})  # fmt: skip
        weight = Counter()
        for key in keys:
            for b in records[key]["builds"]:
                weight[to_id(b["item"])] += float(b["share"]) * wt(key)
        plain = sum(v for k, v in weight.items() if k not in mine)
        given = followed(said, in_window, {k: v / plain for k, v in weight.items()} if plain > 0 else {})
        split = given if given is not None else said.get("shares") or said.get("start") or {}
        fallback = [to_id(x) for x in said.get("fallback") or []]
        status_item = to_id(said.get("status_move_item") or "") or None
        for k in [*split, *(said.get("fallback") or []), said.get("status_move_item"), *(said.get("plus") or [])]:
            if k and k != "other":
                names[to_id(k)] = shown_names.get(to_id(k), k) if k == to_id(k) else k
        split_ids = sorted((to_id(k) for k in split if k != "other"), key=lambda i: (-max(float(v) for k, v in split.items() if to_id(k) == i), i))
        base = builds_dist.base_targets({**raw, "species": name}) if raw else {}
        base = base or ({k: v / sum(held.values()) for k, v in held.items()} if held else {})
        target = builds_dist.owner_split(sid, base, given) if said else base
        is_owner = bool(split_ids or said.get("raise") or said.get("never"))
        shown = seen[sid]["item"]
        confirm_only = bool(said.get("confirm")) and not is_owner
        ab_held = Counter()
        for b in entry.get("builds") or []:
            ab_held[to_id(b["ability"])] += float(b["share"])
        ab_names = {to_id(b["ability"]): b["ability"] for b in entry.get("builds") or []}
        kept_ab = builds_dist.owner_facts().get((sid, "ability"), set())
        real_items = {to_id(x) for x in builds_dist.owner_facts().get((sid, "item"), set())}

        def status_of(b: dict) -> list[str]:
            return [] if sid in ONE_MOVE else [m for m in b["moves"] if auto.has_status_move({"moves": [m]})]  # Scarf Ditto

        # the attacking moves the species showed most, then its shared builds' (what a guessed status move gives way to)
        attacks = [m for m, _ in seen[sid]["move"].most_common() if not auto.has_status_move({"moves": [m]})]
        for b in sorted(entry.get("builds") or [], key=lambda x: -float(x["share"])):
            attacks += [m for m in b["moves"] if not auto.has_status_move({"moves": [m]})]
        attacks = list(dict.fromkeys(attacks))

        def shown_status(b: dict, c: dict) -> list[str]:
            """The build's status moves the battle showed; every one of them off an owner-split species, where a
            guessed status move is not ours to replace."""
            if not split_ids:
                return status_of(b)
            told = {to_id(m) for m in c.get("moves") or []}
            return [m for m in status_of(b) if to_id(m) in told]

        def swapped(b: dict, c: dict) -> list[str] | None:
            """The build's moves with every guessed status move replaced by an attacking move; None when the species
            showed too few to fill the set."""
            told = {to_id(m) for m in c.get("moves") or []}
            have = {to_id(m) for m in b["moves"]}
            spare = [m for m in attacks if to_id(m) not in have]
            out = []
            for m in b["moves"]:
                if m in status_of(b) and to_id(m) not in told:
                    if not spare:
                        return None
                    m = spare.pop(0)
                out.append(m)
            return out

        units, fixed, where = [], Counter(), {}
        for key in keys:
            rec = records[key]
            c = rec.get("confirmed") or {}
            for i, b in enumerate(rec["builds"]):
                uid = f"{key}#{i}"
                where[uid] = (key, i)
                if c.get("item") or c.get("mega"):
                    if not (status_item and shown_status(b, c)):  # a shown status move stands outside the split
                        fixed[to_id(b["item"])] += float(b["share"]) * wt(key)
                    if split_ids and to_id(b["item"]) not in split_ids:
                        RESIDUAL.append({"key": key, "species": name, "item": b["item"],
                                         "share": float(b["share"]) * wt(key),
                                         "reason": "the item or Mega was confirmed in battle"})  # fmt: skip
                else:
                    units.append((uid, float(b["share"]) * wt(key), to_id(b["item"])))

        never_ids = {to_id(x) for x in said.get("never") or []}
        speed_cache: dict[tuple[str, str], bool] = {}

        def speed_bad(uid: str, item: str) -> bool:
            """Whether the build holding `item` is outside the speed the battle bounded (a Choice Scarf on a
            Pokémon ours outsped), where it is inside them as it stands."""
            if (uid, item) not in speed_cache:
                rec, b, c = build_of(uid)
                was = auto.keep({**b, "species": rec["species"]}, c, None, set(), lex, dex)
                now = auto.keep({**b, "species": rec["species"], "item": _item_name(item, names)}, c, None, set(), lex, dex)
                speed_cache[uid, item] = now == "outside the speed bounds" and was != now
            return speed_cache[uid, item]

        def build_of(uid: str) -> tuple[dict, dict, dict]:
            key, i = where[uid]
            rec = records[key]
            return rec, rec["builds"][i], rec.get("confirmed") or {}

        def blocked(uid: str, item: str) -> str | None:
            """Why this build cannot hold the item, else None."""
            rec, b, c = build_of(uid)
            if item in auto.teammate_items(cards.get(where[uid][0]), rec["species"]):
                return "a teammate holds it"
            if item in {to_id(x) for x in c.get("ruled_out") or []}:
                return "the battle ruled it out"
            if item in mine:
                return "a Mega stone is never assigned"
            if item in never_ids:
                return "the owner rules it out"
            if item in SPEED_ITEMS and to_id(b["item"]) != item and (c.get("speed") or {}) and speed_bad(uid, item):
                return "outside the battle's speed bounds"
            if item in auto.NO_STATUS and status_of(b) and (shown_status(b, c) or swapped(b, c) is None):
                return "it holds a status move"
            return None

        def fits(uid: str, item: str) -> bool:
            if blocked(uid, item) or item not in names:
                return False
            # a replacement is never itself a rare item
            return is_owner or target.get(item, 0.0) >= PLAUSIBLE or share_of(shown, item) >= PLAUSIBLE

        def movable(uid: str, item: str) -> bool:
            _, b, _ = build_of(uid)
            src = (b.get("source") or {}).get("item") if isinstance(b.get("source"), dict) else None
            if item in mine or item in real_items:
                return False  # an assumed Mega is another set, not an item to swap; nor is an item the owner said is real
            if is_owner:
                return True
            if not target or not implausible(item, src, shown, target):
                return False
            if item in auto.NO_STATUS and not said:
                # a hidden item (it never shows in battle) is not settled from guesses: it goes to the owner's list
                HIDDEN[name, _item_name(item, names)] += float(b["share"])
                return False
            return not (confirm_only and item in auto.NO_STATUS)  # the owner confirmed the species: its hidden items stay

        def plausible_others(uid: str, without: tuple[str, ...] = ()) -> list[str]:
            # what the species really showed first, then the reference's heaviest
            order = sorted(base.items(), key=lambda kv: (-share_of(shown, kv[0]), -kv[1], kv[0]))
            free = [k for k, _ in order if k not in without and k in names and not blocked(uid, k)]
            return ([k for k in free if base.get(k, 0.0) >= PLAUSIBLE or share_of(shown, k) >= PLAUSIBLE]
                    or (free[:1] if never_ids else []))  # an item the owner rules out gives way to anything else

        forced: dict[str, tuple[str, str, str]] = {}  # unit -> (item, rule, why)
        if split_ids:
            for uid, _, item in units:
                if not movable(uid, item):
                    continue
                _, b, c = build_of(uid)
                if status_item and shown_status(b, c) and not blocked(uid, status_item):
                    forced[uid] = (status_item, "status", "it holds a status move")
                    continue
                causes = [blocked(uid, k) for k in split_ids]
                if all(causes):
                    nxt = next((k for k in fallback if not blocked(uid, k)), None)
                    nxt = nxt or next(iter(plausible_others(uid, tuple(split_ids))), None)
                    if nxt:
                        forced[uid] = (nxt, "fallback", "; ".join(sorted(set(causes))))
        alloc = [u for u in units if u[0] not in forced]
        goal = {k: v for k, v in target.items() if k not in mine}
        if split_ids and goal:
            # the Mega stones are never assigned: the other items share what the assumed Megas leave
            total = sum(w for _, w, _ in alloc) + sum(fixed.values())
            megas = sum(w for _, w, item in alloc if item in mine) + sum(v for k, v in fixed.items() if k in mine)
            scale = sum(goal.values())
            goal = {k: v / scale * (1 - megas / total) for k, v in goal.items()} if total > 0 and scale > 0 else goal
        # (else) the Mega stones keep their share of the species: their records are counted, never moved
        picked = allocate(alloc, dict(fixed), goal, fits, movable) if (is_owner or target) and goal else {}
        if said:
            FIXED[name] = {"fixed": dict(fixed), "forced": Counter(v[0] for v in forced.values()),
                           "forced_weight": sum(w for u, w, _ in units if u in forced),
                           "alloc_weight": sum(w for _, w, _ in alloc)}  # fmt: skip
        if said:
            TARGETS[name] = {"split": dict(split), "goal": dict(goal) if split_ids else {}, "names": dict(names),
                             "megas": sorted(mine), "confirm_only": confirm_only}  # fmt: skip

        def settle_units(freeze: bool) -> tuple[dict[str, list[dict]], list[dict], list[dict]]:
            """(record key -> its builds, the changes, the builds left outside the split); `freeze`: no item changes."""
            touched: dict[str, list[dict]] = {}
            sp_changes: list[dict] = []
            sp_resid: list[dict] = []
            for uid, w, item in units:
                key, i = where[uid]
                rec, b, c = build_of(uid)
                nb, why = dict(b), []
                src = dict(b.get("source")) if isinstance(b.get("source"), dict) else {}
                want, rule, cause = forced.get(uid) or (picked.get(uid, item), "owner" if is_owner else "implausible", "")
                if freeze:
                    want, cause = item, ""
                if want != item:
                    nb["item"] = _item_name(want, names)
                    src["item"] = "authored"
                    why.append((rule, "item", b["item"], nb["item"]))
                # ability
                ab = to_id(b["ability"])
                if (not c.get("ability") and ab not in kept_ab and ab_held and ab_held[ab] / sum(ab_held.values()) < PLAUSIBLE
                        and (sum(seen[sid]["ability"].values()) < MIN_REVEALS or share_of(seen[sid]["ability"], ab) < PLAUSIBLE)
                        and not seen[sid]["ability"][ab]):  # fmt: skip
                    top = max(ab_held, key=lambda k: ab_held[k])
                    if top != ab:
                        nb["ability"] = ab_names[top]
                        src["ability"] = "authored"
                        why.append(("ability", "ability", b["ability"], nb["ability"]))
                # a guessed status move gives way to the owner's split (a shown one never does)
                if split_ids and to_id(nb["item"]) in auto.NO_STATUS and status_of(nb) and not shown_status(nb, c):
                    moves = swapped(nb, c)
                    if moves is not None:
                        why += [("guessed-status", "move", o, n) for o, n in zip(nb["moves"], moves, strict=True) if o != n]
                        nb["moves"] = moves
                        src["moves"] = "authored"
                # coherence: the item gives way, never a shown move (a status move is real)
                if (not freeze and to_id(nb["item"]) in auto.NO_STATUS and status_of(nb)
                        and to_id(nb["item"]) not in real_items):  # fmt: skip
                    cands = [status_item, *split_ids, *fallback, *plausible_others(uid)]
                    other = next((k for k in cands if k and k not in auto.NO_STATUS and k in names and not blocked(uid, k)), None)
                    if other:
                        nb["item"] = _item_name(other, names)
                        src["item"] = "authored"
                        why = [x for x in why if x[1] != "item"] + [("coherence", "item", b["item"], nb["item"])]
                        cause = "it holds a status move"
                final = to_id(nb["item"])
                ok = True
                if why:
                    nb["source"] = src
                    nb["reason"] = (f"{b.get('reason') or ''} Re-itemed 20 Dec 2026 ("
                                    + "; ".join(f"{r}: {p} {o} -> {n}" for r, p, o, n in why) + ").").strip()  # fmt: skip
                    norm, problems = normalize({**nb, "species": rec["species"]}, lex)
                    refused = (problems or ["CG cannot read the build"] if norm is None or problems
                               else legal([{**nb, **norm}])[0] or auto.keep({**nb, "species": rec["species"]}, c, None, set(), lex, dex))  # fmt: skip
                    refused = "; ".join(refused) if isinstance(refused, list) else refused
                    if refused and refused == auto.keep({**b, "species": rec["species"]}, c, None, set(), lex, dex):
                        refused = None  # it was outside the battle's evidence before the change, and is no further out
                    ok = not refused
                    if not ok:
                        final = item  # CG refuses it, or it no longer fits the battle's evidence: left as it was
                if split_ids:
                    HELD.append({"species": name, "item": final, "share": w,
                                 "blocked": [k for k in split_ids if k != final and blocked(uid, k)]})  # fmt: skip
                if split_ids and final not in split_ids:
                    if not ok:
                        reason = f"left as it was, the change is refused: {refused}"
                    elif final in mine:
                        reason = "an assumed Mega: another set, never re-itemed"
                    elif final in real_items:
                        reason = "an item the owner said is real"
                    elif uid in forced or cause:
                        reason = f"{'status move' if rule == 'status' or cause == 'it holds a status move' else 'fallback'}: {cause}"
                    elif all(blocked(uid, k) for k in split_ids):
                        reason = "fallback: " + "; ".join(sorted({blocked(uid, k) or "" for k in split_ids}))
                    elif float(split.get("other", 0.0)) > 0 and final in target:
                        blocks = sorted({x for x in (blocked(uid, k) for k in split_ids) if x})
                        # with some of the split's items ruled out for it and the others at their share, the build
                        # keeps what it has: the evidence, not the split's 'other' share, put it there
                        reason = (f"fallback: {'; '.join(blocks)}; the split's other items are at their share" if blocks
                                  else "the split's 'other' share")
                    else:
                        blocks = sorted({blocked(uid, k) or "its quota is full" for k in split_ids})
                        reason = "kept, nothing else fits: " + "; ".join(blocks)
                    sp_resid.append({"key": key, "species": name, "item": _item_name(final, names) if final != item else b["item"],
                                     "share": w, "reason": reason})  # fmt: skip
                if not why or not ok:
                    continue
                builds = touched.setdefault(key, [dict(x) for x in rec["builds"]])
                builds[i] = nb
                top_i = max(range(len(rec["builds"])), key=lambda j: rec["builds"][j]["share"])
                for r, p, o, n in why:
                    sp_changes.append({"key": key, "species": rec["species"], "rule": r, "part": p, "old": o, "new": n,
                                    "share": w, "top": i == top_i, "date": rec.get("date")})  # fmt: skip
            return touched, sp_changes, sp_resid

        touched, sp_changes, sp_resid = settle_units(False)
        if confirm_only and touched:
            after = Counter()
            for key in keys:
                for b in touched.get(key) or records[key]["builds"]:
                    after[to_id(b["item"])] += float(b["share"]) * wt(key)
            total = sum(weight.values())
            if total > 0 and max(abs(after[k] - weight[k]) for k in set(after) | set(weight)) / total > CONFIRM_SHIFT:
                touched, sp_changes, sp_resid = settle_units(True)  # the owner said to leave it: no item changes
        changes += sp_changes
        RESIDUAL.extend(sp_resid)
        for key, builds in touched.items():
            merged: dict[tuple, dict] = {}
            for b in builds:
                k = auto.same_build(b)
                merged[k] = {**merged[k], "share": round(merged[k]["share"] + b["share"], 6)} if k in merged else b
            new[key] = list(merged.values())
    return new, changes


def summary(changes: list[dict]) -> dict:
    rows = {c["key"] for c in changes}
    top_rows = {c["key"] for c in changes if c["top"]}
    by_rule = Counter()
    for rule in RULES:
        by_rule[rule] = len({c["key"] for c in changes if c["rule"] == rule})
    largest = Counter((c["species"], c["rule"], c["part"], c["old"], c["new"]) for c in changes if c["top"])
    return {"records_changed": len(rows), "records_top_build_changed": len(top_rows), "by_rule": dict(by_rule),
            "largest": [[*k, n] for k, n in largest.most_common(15)]}  # fmt: skip

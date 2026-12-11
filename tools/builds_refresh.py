"""The store's confirmed parts brought up to date with the evidence cards, and the records whose builds now contradict
them (run through tools/builds_store.py).

    python tools/builds_store.py refresh [--cards output/builds_sweep] [--dry-run]
    python tools/builds_store.py conflicts [--cards output/builds_sweep] [--out FILE]

refresh: every record's "confirmed" is rebuilt from its card as tools/builds_cards.py writes it now: the moves, the
item and how it showed, the ability, the Mega form, the speed bounds of the usable facts only, "ruled_out" (the items
the battle ruled out, by name) and "illusion" (the card's Illusion attribution, or null); the record's "brought" is
the card's (an Illusion can change it). The builds are kept.

conflicts: every record whose builds contradict its confirmed parts or the evidence, with the kinds:
- missing_confirmed: a build lacks a confirmed move, item or ability, or the stone of a confirmed Mega;
- ruled_out_item: a build holds an item the battle ruled out;
- speed: a build's speed is outside the confirmed bounds (an unseen Choice Scarf counts x1.5, as merge notes it);
- void_mega_reason: a non-stone build of a species with a stone whose reason leans on a teammate's Mega ("non-Mega:
  X Mega Evolved", "the team's Mega", "one Mega per team", "holds the Mega", "a second stone"); void under the
  owner's Mega rule: any number of stones per team, one Mega Evolution per battle;
- item_clause: the battle's records admit no choice of one build each whose items all differ (the smallest sets of
  records that leave too few items are listed);
- no_stone_despite_data: no build of a species with a Mega stone holds one, nothing confirmed rules the stone out (an
  item shown, a Mega, the stones ruled out), and the species' observed stone rate in the store (Megas confirmed per
  brought record) or CG's pool stone share is at least STONE_RATE.
It also lists the species with no-evidence records (never brought, or nothing revealed and no world builds), which
get one shared distribution.
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from builds_common import Lex, json_text, load_cards, load_store, pool_builds, store_text, to_id, today, write_text

from pcsa.network.builds import Dex

STONE_RATE = 0.2  # observed or pool stone share from which a record without a stone build is listed
CONFLICTS_SCHEMA = "pcsa-builds-conflicts/1"
# a reason that leans on a teammate's Mega to give a non-stone item (reviewed against every reason of 5 Dec)
VOID_MEGA = re.compile(
    r"""non-?mega\s*:\s*[\w' -]+?\bmega[- ]?evolv
    | \bteam(?:'s|s)?\s+(?:one\s+|only\s+|likeliest\s+)?mega\b
    | \bis\s+the\s+(?:team(?:'s)?\s+)?(?:one\s+)?mega\b
    | \bholds\s+the\s+(?:team(?:'s)?\s+)?mega\b
    | \bone\s+mega\s+(?:per|a|each)\s+(?:team|battle|side)\b
    | \bonly\s+one\s+mega\b
    | \bteammate(?:'s|s'|s)?\s+(?:[\w-]+\s+){0,3}?mega\b
    | \b(?:mega|stone)\s+slot\b
    | \bsecond\s+(?:mega|stone)\b
    | \bsaved\s+the\s+mega\b
    | \balready\s+(?:mega[- ]evolved|has\s+(?:a|the)\s+mega|used\s+(?:its|the)\s+mega)""",
    re.I | re.X,
)
# a clause that states the rule rightly ("a teammate's Mega does not rule out a stone")
BENIGN = re.compile(
    r"does\s+not\s+rule|doesn't\s+rule|not\s+ruled?\s+(?:\w+\s+){0,2}out|many\s+stones|says\s+nothing|no\s+evidence",
    re.I,
)


def confirmed_of(card: dict) -> dict:
    """A card's confirmed parts as the store keeps them."""
    r, speed = card["revealed"], card["speed"]
    bounds = speed["bounds"] if any(f.get("usable", True) for f in speed.get("facts") or []) else {}
    ruled = list(dict.fromkeys(x["item"] for x in card.get("items_ruled_out") or []))
    return {"moves": list(r["moves"]), "item": r["item"], "item_how": r["item_how"], "ability": r["ability"],
            "mega": r["mega"], "speed": {"min_speed": bounds.get("min_speed"), "max_speed": bounds.get("max_speed")},
            "ruled_out": ruled, "illusion": card.get("illusion")}  # fmt: skip


def stone_table(lex: Lex) -> dict[str, list[str]]:
    """Base species id -> the Mega stones CG knows for it (display names; Tatsugiri-Curly-Mega counts too)."""
    out: dict[str, set[str]] = defaultdict(set)
    for sid, sp in lex.species.items():
        stone = sp.get("requiredItem")
        if "Mega" in str(sp.get("forme") or "").split("-") and stone and to_id(stone) in lex.items:
            out[lex.base(sid)].add(stone)
    return {k: sorted(v) for k, v in out.items()}


def mega_stone(confirmed: dict, lex: Lex) -> str | None:
    """The stone a confirmed Mega form needs, else None."""
    return (
        (lex.species.get(to_id(confirmed.get("mega"))) or {}).get("requiredItem") if confirmed.get("mega") else None
    )


def speed_of(b: dict, confirmed: dict, dex: Dex) -> int | None:
    """The build's speed as the confirmed bounds count it: x1.5 with a Choice Scarf the battle did not show (the
    bounds then assumed none)."""
    spe = dex.speed(
        to_id(b["species"]), to_id(b["nature"]), [b["points"][k] for k in ("hp", "atk", "def", "spa", "spd", "spe")]
    )
    if spe is not None and to_id(b["item"]) == "choicescarf" and not confirmed.get("item"):
        spe = int(spe * 1.5)
    return spe


def speed_fits(b: dict, confirmed: dict, dex: Dex) -> bool:
    lo, hi = (confirmed.get("speed") or {}).get("min_speed"), (confirmed.get("speed") or {}).get("max_speed")
    spe = speed_of(b, confirmed, dex)
    return spe is None or ((lo is None or spe >= lo) and (hi is None or spe <= hi))


def speed_notes(b: dict, confirmed: dict, dex: Dex) -> list[str]:
    if speed_fits(b, confirmed, dex):
        return []
    lo, hi = confirmed["speed"]["min_speed"], confirmed["speed"]["max_speed"]
    return [
        f"{b['item']} {b['nature']} {b['points']['spe']} Speed points: speed {speed_of(b, confirmed, dex)} outside {lo}..{hi}"
    ]


def void_mega_clauses(reason: str) -> list[str]:
    """The clauses of a reason that lean on a teammate's Mega."""
    return [c.strip() for c in re.split(r";|\.\s", reason or "") if VOID_MEGA.search(c) and not BENIGN.search(c)]


# ---- refresh


def refresh_store(store: dict, cards: dict[str, dict]) -> tuple[dict[str, int], list[str]]:
    """Rebuild each record's confirmed parts and brought from its card, in place: (records changed per field, the
    keys without a card)."""
    changed: dict[str, int] = defaultdict(int)
    missing = []
    for key, rec in store["records"].items():
        card = cards.get(key)
        if card is None:
            missing.append(key)
            continue
        new = confirmed_of(card)
        old = rec.get("confirmed") or {}
        fields = [k for k in sorted(set(new) | set(old)) if new.get(k) != old.get(k)]
        if rec.get("brought") != card["brought"]:
            fields.append("brought")
        for k in fields:
            changed[k] += 1
        if fields:
            changed["records"] += 1
            rec.update({"brought": card["brought"], "confirmed": new, "updated": today()})
    return dict(sorted(changed.items())), missing


def refresh(args: argparse.Namespace) -> int:
    store, cards = load_store(args.store), load_cards(args.cards)
    changed, missing = refresh_store(store, cards)
    print(f"{len(store['records'])} records; changed: {changed or 'none'}")
    for key in missing:
        print(f"no card for {key}: kept as it was")
    new = sorted(set(cards) - set(store["records"]))
    if new:
        print(
            f"{len(new)} cards not in the store yet (run seed): {', '.join(new[:6])}{' ...' if len(new) > 6 else ''}"
        )
    if not args.dry_run and write_text(args.store, store_text(store)):
        print(f"wrote {args.store}")
    return 0


# ---- conflicts


def record_conflicts(rec: dict, card: dict | None, lex: Lex, dex: Dex, stones: dict[str, list[str]]) -> list[dict]:
    """A record's conflicts of the per-build kinds: [{kind, build, what}]."""
    c, out = rec["confirmed"], []
    stone = mega_stone(c, lex)
    ruled = {to_id(i) for i in c.get("ruled_out") or []}
    why = {to_id(x["item"]): f"turn {x['turn']}: {x['why']}" for x in (card or {}).get("items_ruled_out") or []}
    has_stone = bool(stones.get(lex.base(to_id(rec["species"]))))
    all_stones = {to_id(s) for ss in stones.values() for s in ss}
    for i, b in enumerate(rec["builds"]):
        held = {to_id(m) for m in b["moves"]}
        lacks = [m for m in c.get("moves") or [] if to_id(m) not in held]
        lacks += [c[k] for k in ("item", "ability") if c.get(k) and to_id(c[k]) != to_id(b[k])]
        if stone and to_id(stone) != to_id(b["item"]) and to_id(stone) != to_id(c.get("item")):
            lacks.append(f"{stone} (Mega {c['mega']})")
        if lacks:
            out.append({"kind": "missing_confirmed", "build": i, "what": f"lacks {', '.join(lacks)}"})
        if to_id(b["item"]) in ruled:
            what = f"{b['item']} ruled out ({why.get(to_id(b['item']), 'by the battle')})"
            out.append({"kind": "ruled_out_item", "build": i, "what": what})
        out += [{"kind": "speed", "build": i, "what": n} for n in speed_notes(b, c, dex)]
        if has_stone and to_id(b["item"]) not in all_stones:
            out += [{"kind": "void_mega_reason", "build": i, "what": f"{b['item']}: {cl}"}
                    for cl in void_mega_clauses(b.get("reason", ""))]  # fmt: skip
    return out


def item_clause_sets(recs: dict[str, dict]) -> list[list[str]]:
    """The smallest sets of a battle's records whose builds hold fewer distinct items than records (by Hall's
    theorem, none exist exactly when one build each with six different items can be chosen)."""
    items = {k: {to_id(b["item"]) for b in r["builds"]} for k, r in sorted(recs.items()) if r["builds"]}
    for size in range(1, len(items) + 1):
        bad = [list(s) for s in combinations(items, size) if len(set().union(*(items[k] for k in s))) < size]
        if bad:
            return bad
    return []


def stone_rates(store: dict, lex: Lex, stones: dict[str, list[str]]) -> dict[str, dict]:
    """Per species id with a stone: brought records, Megas confirmed, the observed rate, CG's pool stone share."""
    seen: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for rec in store["records"].values():
        sid = to_id(rec["species"])
        if rec["brought"]:
            seen[sid][0] += 1
            c = rec["confirmed"]
            seen[sid][1] += bool(c.get("mega")) or to_id(c.get("item")) in {
                to_id(s) for s in stones.get(lex.base(sid), [])
            }
    pool = pool_builds()
    out = {}
    for sid in sorted({to_id(r["species"]) for r in store["records"].values()}):
        own = {to_id(s) for s in stones.get(lex.base(sid), [])}
        if not own:
            continue
        builds = pool.get(sid) or []
        total = sum(n for _, n in builds)
        brought, megas = seen[sid]
        out[sid] = {"stones": stones[lex.base(sid)], "brought": brought, "megas": megas,
                    "observed": round(megas / brought, 3) if brought else 0.0,
                    "pool": round(sum(n for b, n in builds if to_id(b["item"]) in own) / total, 3) if total else 0.0}  # fmt: skip
    return out


def no_stone(rec: dict, lex: Lex, stones: dict[str, list[str]], rates: dict[str, dict]) -> str | None:
    """Why the record should hold a stone it has no build with, else None."""
    sid, c = to_id(rec["species"]), rec["confirmed"]
    own = stones.get(lex.base(sid)) or []
    rate = rates.get(sid)
    if not own or rate is None or not rec["builds"] or c.get("item") or c.get("mega"):
        return None
    if any(to_id(b["item"]) in {to_id(s) for s in own} for b in rec["builds"]):
        return None
    left = [s for s in own if to_id(s) not in {to_id(i) for i in c.get("ruled_out") or []}]
    if not left or max(rate["observed"], rate["pool"]) < STONE_RATE:
        return None
    return (f"no build holds {' or '.join(left)}: {rate['megas']} Megas in {rate['brought']} brought, "
            f"CG pool stone share {rate['pool']:.0%}")  # fmt: skip


def no_evidence(rec: dict, card: dict | None) -> bool:
    """Never brought, or brought and nothing revealed (no part, usable speed fact or ruling) and no world build."""
    if not rec["brought"]:
        return True
    if card is None:
        return False
    r = card["revealed"]
    shown = any(r.get(k) for k in ("moves", "item", "ability", "mega")) or card.get("items_ruled_out")
    usable = any(f.get("usable") for f in card["speed"].get("facts") or [])
    return not (shown or usable or card["world_builds"].get("builds"))


def find_conflicts(store: dict, cards: dict[str, dict], lex: Lex, dex: Dex) -> dict:
    stones = stone_table(lex)
    rates = stone_rates(store, lex, stones)
    records: dict[str, dict] = {}
    stoneless: list[dict] = []

    def add(key: str, found: list[dict]) -> None:
        if found:
            rec = store["records"][key]
            entry = records.setdefault(key, {"species": rec["species"], "battle_id": rec["battle_id"],
                                             "brought": rec["brought"], "reviewed_by": rec.get("reviewed_by"),
                                             "kinds": [], "conflicts": []})  # fmt: skip
            entry["conflicts"] += found
            entry["kinds"] = sorted({*entry["kinds"], *(f["kind"] for f in found)})

    battles: dict[str, dict[str, dict]] = defaultdict(dict)
    no_ev: dict[str, dict] = {}
    for key, rec in sorted(store["records"].items()):
        card = cards.get(key)
        battles[rec["battle_id"]][key] = rec
        add(key, record_conflicts(rec, card, lex, dex, stones))
        if why := no_stone(rec, lex, stones, rates):
            add(key, [{"kind": "no_stone_despite_data", "what": why}])
        if not stones.get(lex.base(to_id(rec["species"]))):
            stoneless += [{"key": key, "build": i, "what": cl} for i, b in enumerate(rec["builds"])
                          for cl in void_mega_clauses(b.get("reason", ""))]  # fmt: skip
        if no_evidence(rec, card):
            e = no_ev.setdefault(
                rec["species"], {"records": 0, "never_brought": 0, "with_world_builds": 0, "keys": []}
            )
            e["records"] += 1
            e["never_brought"] += not rec["brought"]
            e["with_world_builds"] += bool(card and card["world_builds"].get("builds"))
            e["keys"].append(key)
    clause: dict[str, dict] = {}
    for bid, recs in sorted(battles.items()):
        sets = item_clause_sets(recs)
        if not sets:
            continue
        clause[bid] = {"sets": sets, "items": {k: sorted({b["item"] for b in r["builds"]}) for k, r in recs.items()}}
        for s in sets:
            for k in s:
                add(k, [{"kind": "item_clause", "what": f"{len(s)} records hold only "
                         f"{', '.join(sorted({b['item'] for x in s for b in recs[x]['builds']}))}"}])  # fmt: skip
    counts: dict[str, int] = defaultdict(int)
    for e in records.values():
        for k in e["kinds"]:
            counts[k] += 1
    return {"schema": CONFLICTS_SCHEMA, "generated": today(), "records_checked": len(store["records"]),
            "records_in_conflict": len(records), "counts": dict(sorted(counts.items())),
            "item_clause_battles": clause, "records": records, "stone_rates": rates,
            "void_mega_reason_stoneless": stoneless,
            "no_evidence": {s: no_ev[s] for s in sorted(no_ev)}}  # fmt: skip


def conflicts(args: argparse.Namespace) -> int:
    store, cards = load_store(args.store), load_cards(args.cards)
    out = find_conflicts(store, cards, Lex(), Dex.load())
    print(f"{out['records_in_conflict']} of {out['records_checked']} records in conflict: {out['counts']}")
    print(f"item clause broken in {len(out['item_clause_battles'])} battles")
    print(f"no-evidence records: {sum(e['records'] for e in out['no_evidence'].values())} "
          f"in {len(out['no_evidence'])} species")  # fmt: skip
    if args.out:
        write_text(Path(args.out), json_text(out))
        print(f"wrote {args.out}")
    return 0

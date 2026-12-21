"""Review the builds store's unreviewed records by deduction, as Champions Gym deduces; list the rest for agents.
    python tools/builds_autoreview.py --distributions FILE [--out FILE] [--flagged FILE] [--keys FILE] [--all] ...
A brought Pokémon takes the builds its worlds hold when the battle's last decision is replayed through CG with the
sweep's distributions as `builds`; one with no evidence takes its species' distribution, less items a teammate
confirmed. Illusion and unreplayable battles are flagged. --compare reports agreement with agents."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from builds_common import (
    SOURCE_PARTS,
    SWEEP,
    Lex,
    agrees,
    json_text,
    legal,
    load_cards,
    load_store,
    normalize,
    pool_builds,
    to_id,
    to_teams_set,
    today,
    write_text,
)
from builds_dist import cleaned_all
from builds_refresh import mega_stone, speed_fits, stone_table
from replay_decision import RUNS

from pcsa.network.builds import Dex

SHARE_DIGITS = 3
MIN_SHARE = 0.02  # a deduced build under this share of the worlds is left out
WORLDS = 64  # CG's most
STONE_SHARE = 0.05  # the stone build kept for a Pokémon that did not evolve
LOOK_BACK = 6  # requests tried from the last, for one CG searched
STATS = ("hp", "atk", "def", "spa", "spd", "spe")


# Champions Gym's deduction ----------------------------------------------------------------------------------------
def table_file(dist: dict, path: Path) -> Path:
    """The distributions as CG's `builds` table: per species its builds with a count by share."""
    table = {sp: [{**to_teams_set({**b, "species": sp}, gender=False), "count": max(1, round(b["share"] * 1000))}
                  for b in e["builds"]] for sp, e in dist.items() if e.get("builds")}  # fmt: skip
    write_text(path, json.dumps(table))
    return path


def battle_folders(runs: Path) -> dict[str, Path]:
    out = {}
    for found in runs.glob("*-run/battle-*/battle_id.json"):
        bid = json.loads(found.read_text(encoding="utf-8")).get("battle_id")
        if bid and (found.parent / "cg-messages.jsonl").is_file():
            out[bid] = found.parent
    return out


def deduce(battle: Path, table: Path, worlds: int) -> dict[str, list[tuple[dict, float]]]:
    """Per opposing species id, the (member, weight) of every world at the battle's last decision CG searched (a
    request it answers without a search, a forced switch with one choice, holds no worlds): CG's deduction."""
    import replay_decision as rd

    ex = rd.exchanges(battle)
    reqs = rd.requests(ex)
    if not reqs:
        raise ValueError("no decision request")
    player, _ = rd.make_player(f"lookahead@depth=1,worlds={worlds},rules=1,unseen=1,builds={table.as_posix()}", None)
    for target in reversed(reqs[-LOOK_BACK:]):
        out = rd.decide(rd.prepared(ex, target), player)
        search = ((out["reply"] or {}).get("notes") or {}).get("search") or {}
        if search.get("worlds"):
            break
    else:
        raise ValueError(f"no worlds in the last {LOOK_BACK} requests ({(out['reply'] or {}).get('error')})")
    found: dict[str, list[tuple[dict, float]]] = {}
    for w in search["worlds"]:
        for m in w.get("three") or []:
            found.setdefault(to_id(m["mon"]), []).append((m, float(w.get("weight") or 0)))
    return found


def as_build(m: dict, species: str, lex: Lex) -> dict:
    """A world member (CG ids) as a build with display names."""
    return {"species": species, "item": lex.lookup("item", m.get("item")) or m.get("item") or "",
            "ability": lex.lookup("ability", m.get("ability")) or m.get("ability") or "",
            "nature": lex.lookup("nature", m.get("nature")) or m.get("nature") or "",
            "points": dict(zip(STATS, (int(v) for v in m["points"]), strict=True)),
            "moves": [lex.lookup("move", x) or x for x in m.get("moves") or []], "level": 50}  # fmt: skip


def stone_build(rec: dict, entry: dict | None, taken: set[str], lex: Lex) -> dict | None:
    """The species' likeliest shared build with a Mega stone that the battle allows, its revealed moves put in (as
    CG's move repair does) when it lacks them; None when the species has no stone or the battle rules it out."""
    confirmed = rec.get("confirmed") or {}
    stones = {
        to_id(x) for x in STONES.setdefault("table", stone_table(lex)).get(lex.base(to_id(rec["species"]))) or []
    }
    stones -= {to_id(i) for i in confirmed.get("ruled_out") or []} | taken
    if not stones or confirmed.get("item") or confirmed.get("mega"):
        return None
    options = [b for b in (entry or {}).get("builds") or [] if to_id(b["item"]) in stones]
    if not options:
        return None
    shown = [m for m in confirmed.get("moves") or []]
    b = max(options, key=lambda b: (sum(to_id(m) in {to_id(x) for x in b["moves"]} for m in shown), b["share"]))
    moves = (shown + [m for m in b["moves"] if to_id(m) not in {to_id(x) for x in shown}])[:4]
    if confirmed.get("ability") and to_id(confirmed["ability"]) != to_id(b["ability"]):
        return None
    repaired = moves != list(b["moves"])
    src = {**dict.fromkeys(SOURCE_PARTS, "authored"), **(b.get("source") or {})}
    if repaired:
        src["moves"] = "authored"
    return {**{k: b[k] for k in ("item", "ability", "nature", "points")}, "species": rec["species"], "level": 50,
            "moves": moves, "share": STONE_SHARE, "source": src,
            "reason": f"kept at {STONE_SHARE} though it did not Mega Evolve (9 Dec 2026 lesson: a stone is less likely,"
                      f" not ruled out){'; its revealed moves put in' if repaired else ''}. {b.get('reason') or ''}"}  # fmt: skip


STONES: dict[str, dict] = {}


def deduced(
    rec: dict, members: list[tuple[dict, float]], entry: dict | None, lex: Lex, taken: set[str]
) -> tuple[list | None, str]:
    """The record's builds from its worlds, or (None, why not)."""
    confirmed = rec.get("confirmed") or {}
    stone = mega_stone(confirmed, lex)
    ruled = {to_id(i) for i in confirmed.get("ruled_out") or []}
    known = {same_build({**b, "species": rec["species"]}): b for b in (entry or {}).get("builds") or []}
    weight: Counter = Counter()
    first: dict[tuple, tuple[dict, dict]] = {}
    total = sum(w for _, w in members) or 1.0
    dropped: Counter = Counter()
    for m, w in members:
        b = as_build(m, rec["species"], lex)
        if not agrees(b, confirmed):
            dropped["misses a confirmed part"] += 1
            continue
        if (stone and to_id(b["item"]) != to_id(stone)) or to_id(b["item"]) in ruled:
            dropped["item"] += 1
            continue
        k = same_build(b)
        weight[k] += w / total
        first.setdefault(k, (b, m))
    kept = [(k, v) for k, v in weight.most_common() if v >= MIN_SHARE]
    if not kept:
        return None, f"no deduced build holds the confirmed parts ({dict(dropped)})"
    m0 = first[kept[0][0]][1]
    facts = m0.get("damage") or {}
    excluded = {k: v for k, v in (m0.get("reasons") or {}).items() if v}
    note = (
        f"auto: Champions Gym's deduction at the battle's last decision ({len(members)} worlds; damage facts "
        f"{facts.get('facts') or 0}, down {facts.get('down') or 0}; candidates excluded: {excluded or 'none'})"
    )
    parts = {k: bool(confirmed.get(k)) for k in ("moves", "item", "ability")}
    builds = []
    for k, v in kept:
        b, m = first[k]
        base = known.get(k)
        src = {**dict.fromkeys(SOURCE_PARTS, "authored"), **((base or {}).get("source") or {})}
        src.update({p: "confirmed" for p, on in parts.items() if on})
        why = (base or {}).get("reason") or f"CG made this build ({m.get('build')}) from the revealed parts"
        builds.append({**b, "share": v, "source": src, "reason": f"{note}. {why}"})
    builds = shares(builds)
    stones = {
        to_id(x) for x in STONES.setdefault("table", stone_table(lex)).get(lex.base(to_id(rec["species"]))) or []
    }
    if not any(to_id(b["item"]) in stones for b in builds) and (extra := stone_build(rec, entry, taken, lex)):
        builds = shares([{**b, "share": b["share"] * (1 - STONE_SHARE)} for b in builds] + [extra])
    return builds, note


# The rules for no evidence ---------------------------------------------------------------------------------------


def evidence(rec: dict, card: dict | None) -> list[str]:
    """What the battle showed of this Pokémon, by kind; empty when nothing."""
    c = rec.get("confirmed") or {}
    speed = c.get("speed") or {}
    out = [k for k in ("moves", "item", "ability", "mega") if c.get(k)]
    if speed.get("min_speed") is not None or speed.get("max_speed") is not None:
        out.append("speed")
    if c.get("ruled_out"):
        out.append("ruled_out")
    if card and card.get("damage"):
        out.append("damage")
    if c.get("illusion") or (card and card.get("illusion")):
        out.append("illusion")
    return out


def teammate_items(card: dict | None, species: str) -> set[str]:
    """The items the battle confirmed on this Pokémon's teammates."""
    items = ((card or {}).get("team") or {}).get("confirmed_items") or {}
    return {to_id(v.get("item")) for k, v in items.items() if to_id(k) != to_id(species) and v.get("item")}


def keep(b: dict, confirmed: dict, stone: str | None, taken: set[str], lex: Lex, dex: Dex) -> str | None:
    """Why the build cannot stand for this record, else None."""
    item = to_id(b.get("item"))
    if not agrees(b, confirmed):
        return "misses a confirmed part"
    if stone and item != to_id(stone):
        return "not the confirmed Mega's stone"
    if item in {to_id(i) for i in confirmed.get("ruled_out") or []}:
        return "item ruled out"
    if item in taken:
        return "item a teammate holds"
    norm, problems = normalize(b, lex)
    if norm is None:
        return "; ".join(problems)
    if not speed_fits({**norm, "species": b["species"]}, confirmed, dex):
        return "outside the speed bounds"
    return None


CHOICE = ("choiceband", "choicescarf", "choicespecs")
NO_STATUS = (*CHOICE, "assaultvest")  # a set with a status move does not hold these


def has_status_move(b: dict) -> bool:
    from pcsa.battle import game

    table = game.cg_table("moves")
    return any((table.get(to_id(m)) or {}).get("category") == "status" for m in b.get("moves") or [])


def item_order(entry: dict) -> list[str]:
    """The species' items, most held first (summed share over its shared builds)."""
    held: Counter = Counter()
    for b in entry.get("builds") or []:
        held[b["item"]] += float(b["share"])
    return [item for item, _ in sorted(held.items(), key=lambda kv: (-kv[1], kv[0]))]


def with_other_item(b: dict, entry: dict, confirmed: dict, taken: set[str], lex: Lex, dex: Dex) -> dict | None:
    """The same set holding the species' next most-held item that no teammate holds and the set can use (no Choice
    item or Assault Vest beside a status move; no Mega stone: that is another set), else None. Item Clause: a
    teammate's confirmed item rules the item out, not the moves, nature and spread that came with it."""
    stones = {to_id(x) for x in STONES.setdefault("table", stone_table(lex)).get(lex.base(to_id(b["species"]))) or []}
    status = has_status_move(b)
    for item in item_order(entry):
        iid = to_id(item)
        if iid == to_id(b["item"]) or iid in taken or iid in stones or (status and iid in NO_STATUS):
            continue
        swapped = {**b, "item": item, "source": {**(b.get("source") or {}), "item": "authored"},
                   "reason": f"{b.get('reason') or ''} Item Clause: a teammate holds {b['item']}, so this set takes "
                             f"{item}, the species' next most held.".strip()}  # fmt: skip
        if keep(swapped, confirmed, None, taken, lex, dex) is None:
            return swapped
    return None


RARE_ITEM = 0.10  # an item under this share of the species' cleaned builds is "a rare one"


def reitem(rec: dict, card: dict | None, entry: dict, lex: Lex, dex: Dex) -> tuple[list[dict], int]:
    """A reviewed record's builds with every item that only a sampled world supplied, and that the species' cleaned
    distribution (tools/builds_dist.py) holds on under RARE_ITEM of its builds, replaced by the species' most-held
    item the battle allows; the set is kept. (the builds, how many changed). A confirmed item, a confirmed Mega and
    an item still common without the worlds are left alone. For the records the rules do not re-settle: those of
    reviewers, seeds and the deduction."""
    confirmed = rec.get("confirmed") or {}
    if confirmed.get("item") or confirmed.get("mega") or not entry.get("builds"):
        return rec.get("builds") or [], 0
    held: Counter = Counter()
    for b in entry["builds"]:
        held[to_id(b["item"])] += float(b["share"])
    taken = teammate_items(card, rec["species"]) | {to_id(i) for i in confirmed.get("ruled_out") or []}
    out, changed = [], 0
    for b in rec.get("builds") or []:
        src = b.get("source") if isinstance(b.get("source"), dict) else {}
        if src.get("item") == "world" and held[to_id(b["item"])] < RARE_ITEM:
            other = with_other_item({**b, "species": rec["species"]}, entry, confirmed, taken, lex, dex)
            if other is not None and held[to_id(other["item"])] >= RARE_ITEM:
                other["reason"] = (f"{b.get('reason') or ''} Item: {other['item']}, the species' most held that the "
                                   f"battle allows; {b['item']} was only a sampled world's.").strip()  # fmt: skip
                out.append(other)
                changed += 1
                continue
        out.append(b)
    merged: dict[tuple, dict] = {}
    for b in out:
        k = same_build(b)
        merged[k] = {**merged[k], "share": merged[k]["share"] + b["share"]} if k in merged else b
    return list(merged.values()), changed


def shares(builds: list[dict]) -> list[dict]:
    """The builds' shares renormalised to sum to exactly 1 at SHARE_DIGITS, the largest absorbing the rounding."""
    total = sum(b["share"] for b in builds)
    out = [{**b, "share": round(b["share"] / total, SHARE_DIGITS)} for b in builds]
    out.sort(key=lambda b: -b["share"])
    out[0]["share"] = round(1 - sum(b["share"] for b in out[1:]), SHARE_DIGITS)
    return [b for b in out if b["share"] > 0]


def settle(rec: dict, card: dict | None, dist: dict, lex: Lex, dex: Dex) -> tuple[list | None, str]:
    """By the rules alone: (the record's builds, a note) or (None, why it is flagged)."""
    seen = evidence(rec, card)
    if "illusion" in seen:
        return None, "illusion"
    entry = dist.get(rec["species"]) or dist.get(lex.species_name(to_id(rec["species"])) or "")
    if not entry or not entry.get("builds"):
        return None, "no shared distribution for the species"
    confirmed = rec.get("confirmed") or {}
    stone = mega_stone(confirmed, lex)
    taken = teammate_items(card, rec["species"])
    kept, dropped = [], Counter()
    for b in entry["builds"]:
        b = {**b, "species": rec["species"]}
        why = keep(b, confirmed, stone, taken, lex, dex)
        if why == "item a teammate holds" and not confirmed.get("item") and not stone:
            # the set still stands (20 Dec 2026): dropping it left the heaviest other build, often a rare one with
            # its own odd moves and ability; only the item is replaced
            other = with_other_item(b, entry, confirmed, taken, lex, dex) if keep(b, confirmed, stone, set(), lex, dex) is None else None
            if other is not None:
                kept.append(other)
                dropped["item a teammate holds: item replaced"] += 1
                continue
        if why:
            dropped[why] += 1
        else:
            kept.append(b)
    merged: dict[tuple, dict] = {}
    for b in kept:  # a replaced item can make two builds the same one
        k = same_build(b)
        merged[k] = {**merged[k], "share": merged[k]["share"] + b["share"]} if k in merged else b
    kept = list(merged.values())
    if not kept:
        return None, f"no shared build holds the evidence ({dict(dropped)})"
    mass = sum(b["share"] for b in kept) / sum(b["share"] for b in entry["builds"])
    parts = {"moves": bool(confirmed.get("moves")), "item": bool(confirmed.get("item")),
             "ability": bool(confirmed.get("ability"))}  # fmt: skip
    note = (f"auto: {rec['species']}'s shared distribution, {len(kept)} of {len(entry['builds'])} builds "
            f"({mass:.0%} of its share)" + (f" holding the battle's {', '.join(seen)}" if seen else ", no evidence")
            + (f"; dropped: {dict(dropped)}" if dropped else ""))  # fmt: skip
    builds = []
    for b in shares(kept):
        src = {**dict.fromkeys(SOURCE_PARTS, "authored"), **(b.get("source") or {})}
        src.update({k: "confirmed" for k, v in parts.items() if v and k in src})
        builds.append({k: b[k] for k in ("share", "item", "ability", "nature", "points", "moves")}
                      | {"species": rec["species"], "level": 50, "source": src,
                         "reason": f"{note}. {b.get('reason') or ''}".strip()})  # fmt: skip
    problems = [p for ps in legal([{**b, **(normalize(b, lex)[0] or {})} for b in builds]) for p in ps]
    if problems:
        return None, f"CG refuses a shared build: {problems[0]}"
    return builds, note


def overlap(a: list[dict], b: list[dict], key) -> float:
    """The share two records' builds put on the same value of key(build): the sum of the smaller shares."""
    pa, pb = Counter(), Counter()
    for x in a:
        pa[key(x)] += x["share"]
    for x in b:
        pb[key(x)] += x["share"]
    return sum(min(pa[k], pb[k]) for k in pa)


def same_build(b: dict) -> tuple:
    return (to_id(b["item"]), to_id(b["ability"]), to_id(b["nature"]), tuple(sorted(to_id(m) for m in b["moves"])),
            tuple(b["points"][k] for k in ("hp", "atk", "def", "spa", "spd", "spe")))  # fmt: skip


def compare(ours: dict, files: list[Path]) -> dict:
    """How the rules' records agree with an agents' records of the same keys, split by evidence."""
    theirs = {}
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        theirs.update(data.get("records", data))
    groups: dict[str, list] = {}
    for key, rec in ours.items():
        other = theirs.get(key)
        if not other or not other.get("builds"):
            continue
        a, b = rec["builds"], other["builds"]
        head = a[0]["reason"].split(". ")[0]
        kind = "deduction" if "deduction" in head else "no evidence" if "no evidence" in head else "rules, evidence"
        groups.setdefault(kind, []).append((
            overlap(a, b, lambda x: to_id(x["item"])),
            overlap(a, b, lambda x: (to_id(x["item"]), to_id(x["nature"]))),
            overlap(a, b, same_build),
            to_id(a[0]["item"]) == to_id(b[0]["item"]),
            same_build(a[0]) == same_build(b[0]),
        ))  # fmt: skip
    out = {}
    for kind, rows in groups.items():
        n = len(rows)
        out[kind] = {"records": n, "item_overlap": round(sum(r[0] for r in rows) / n, 3),
                     "item_nature_overlap": round(sum(r[1] for r in rows) / n, 3),
                     "build_overlap": round(sum(r[2] for r in rows) / n, 3),
                     "first_item_same": round(sum(r[3] for r in rows) / n, 3),
                     "first_build_same": round(sum(r[4] for r in rows) / n, 3)}  # fmt: skip
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--distributions", type=Path, required=True, help="the sweep's distributions.json")
    ap.add_argument("--out", type=Path, default=SWEEP / "reviewed" / "auto.json")
    ap.add_argument("--flagged", type=Path, default=None, help="default: <out> with -flagged before .json")
    ap.add_argument("--worlds", type=int, default=WORLDS, help="the worlds of each deduction (CG allows 1..64)")
    ap.add_argument("--keys", type=Path, default=None, help="a JSON list of store keys: only these")
    ap.add_argument("--raw-distributions", action="store_true",
                    help="use the distributions as written (items and abilities a sampled world supplied included)")
    ap.add_argument("--all", action="store_true", help="reviewed records too (to compare with an agents' review)")
    ap.add_argument(
        "--compare", type=Path, nargs="+", default=None, help="an agents' reviewed files: report agreement"
    )
    a = ap.parse_args(argv)
    lex, dex, store = Lex(), Dex.load(), load_store()
    cards = load_cards()
    dist = json.loads(a.distributions.read_text(encoding="utf-8"))["species"]
    if not a.raw_distributions:  # the worlds' share taken out of the shared builds' support (tools/builds_dist.py)
        dist, cleaned_notes = cleaned_all(dist, pool_builds())
        print(json.dumps({"distributions_cleaned": len(cleaned_notes)}))
    wanted = set(json.loads(a.keys.read_text(encoding="utf-8"))) if a.keys else None
    todo = {key: rec for key, rec in sorted(store["records"].items())
            if (key in wanted if wanted is not None else a.all or not rec.get("reviewed_by"))}  # fmt: skip
    folders = battle_folders(RUNS)
    table = table_file(dist, a.out.with_name(a.out.stem + "-table.json"))
    worlds: dict[str, dict | str] = {}
    for bid in sorted({rec["battle_id"] for rec in todo.values() if rec.get("brought")}):
        try:
            worlds[bid] = deduce(folders[bid], table, a.worlds) if bid in folders else "no battle folder"
        except Exception as error:  # noqa: BLE001  one battle the replay cannot follow is flagged, not fatal
            worlds[bid] = f"replay failed: {type(error).__name__}: {error}"
    records, flagged, why = {}, {}, Counter()
    for key, rec in todo.items():
        card = cards.get(key)
        found = worlds.get(rec["battle_id"])
        if "illusion" in evidence(rec, card):
            builds, note, by = None, "illusion", None
        elif rec.get("brought") and isinstance(found, str):
            builds, note, by = None, found, None
        elif rec.get("brought") and found and found.get(key.split("/")[1]):
            entry = dist.get(rec["species"]) or dist.get(lex.species_name(to_id(rec["species"])) or "")
            builds, note = deduced(rec, found[key.split("/")[1]], entry, lex, teammate_items(card, rec["species"]))
            by = "auto:deduction"
        else:
            builds, note = settle(rec, card, dist, lex, dex)
            by = "auto:rules"
        if builds is None:
            flagged[key] = note
            why["flagged: " + note.split(" (")[0].split(":")[0]] += 1
            continue
        records[key] = {"battle_id": rec["battle_id"], "date": rec["date"], "species": rec["species"],
                        "brought": rec["brought"], "confirmed": rec["confirmed"], "builds": builds,
                        "reviewed_by": by, "updated": today()}  # fmt: skip
        why[by + (", no evidence" if note.endswith("no evidence") else "")] += 1
    if a.compare:
        print(json.dumps(compare(records, a.compare), indent=1))
        return 0
    flagged_path = a.flagged or a.out.with_name(a.out.stem + "-flagged.json")
    write_text(a.out, json_text({"schema": "pcsa-builds-review/1", "batch": "auto", "records": records}))
    write_text(flagged_path, json_text({"flagged": flagged, "battles": sorted({k.split("/")[0] for k in flagged})}))
    print(json.dumps({"settled": len(records), "flagged": len(flagged), "by": dict(why.most_common())}, indent=1))
    print(f"wrote {a.out} and {flagged_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

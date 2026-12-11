"""The canonical store of Reg M-D opposing builds, assets/sets/builds_md.json (schema pcsa-builds-md/1).

    uv run python tools/builds_store.py seed [--cards output/builds_sweep] [--dry-run]
    uv run python tools/builds_store.py merge REVIEWED.json [...] [--dry-run]
    uv run python tools/builds_store.py gaps [--json]
    uv run python tools/builds_store.py refresh [--cards output/builds_sweep] [--dry-run]
    uv run python tools/builds_store.py conflicts [--cards output/builds_sweep] [--out FILE]

One record per opposing Pokémon of every battle's preview, keyed "<battle_id>/<species_id>":
{"battle_id", "date", "slot" (preview order), "species", "brought", "confirmed": {"moves", "item", "item_how",
"ability", "mega", "speed": {"min_speed", "max_speed"}, "ruled_out": [item names], "illusion": the card's or null},
"builds": [{"share", "item", "ability", "nature", "points", "moves", "level", "source": {"moves", "item", "ability",
"nature", "points"}, "reason"}], "reviewed_by", "updated"}. The shares of one record sum to 1; a source is one of confirmed, world, pool, ladder,
web, authored.

seed: each card (tools/builds_cards.py) not yet in the store becomes a record with a data-only first guess: the
confirmed parts over the heaviest world build that agrees with them, else the best-agreeing pool, ladder or store
build, else the heaviest world build or nearest build at all; of those Champions Gym accepts, the first whose speed
fits the confirmed bounds, else the first (its reason says so); reviewed_by null. A record no guess can be made
for has no builds (a gap).

merge: reviewed records (a file of {"records": {key: record}}, keys already in the store) replace the store's
builds once every build is complete (four distinct moves, item, ability, nature, points within 32 each and 66 in
all, level 50), legal under CG's singles ruleset (cg.team_problems on a team of six copies), holds the confirmed
parts (and the stone of a confirmed Mega), holds no item the battle ruled out, and the shares are positive and sum to
1; a record failing any check is refused with its reasons and the others are merged. A build whose speed falls outside the confirmed bounds is reported, not refused (an unseen
Choice Scarf or ability can explain it). The store is written sorted and stable.

gaps: the records without a complete build, by species.

refresh and conflicts (tools/builds_refresh.py): rebuild every record's confirmed parts from the current cards, and
list the records whose builds contradict them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from builds_common import (
    SHARE_EPS,
    SOURCE_PARTS,
    SOURCES,
    STORE,
    SWEEP,
    Lex,
    agreement,
    agrees,
    is_complete,
    legal,
    load_cards,
    load_store,
    normalize,
    plain,
    store_text,
    to_id,
    today,
    write_text,
)
from builds_refresh import (
    confirmed_of,
    conflicts,
    mega_stone,
    refresh,
    speed_fits,
    speed_notes,
)

from pcsa.network.builds import Dex


def candidates(card: dict) -> list[tuple[dict, str, str]]:
    """(build, source, why) in the order a first guess takes them: those that agree with the reveal (world builds
    first), then every one by how much of the reveal it holds."""
    shown = card["revealed"]
    world = [(b, "world", f"world build (share {b['share']})") for b in card["world_builds"]["builds"]]
    near = [(b, "ladder" if b["source"] in ("ladder", "store") else "pool", f"{b['source']} build (count {b['count']})")
            for b in card["pool_matches"]]  # fmt: skip
    first = [(b, src, f"heaviest agreeing {why}") for b, src, why in world + near if agrees(b, shown)]
    rest = sorted(world + near, key=lambda c: agreement(c[0], shown), reverse=True)
    return first + [(b, src, f"nearest {why}") for b, src, why in rest]


def fill(confirmed: dict, base: dict, source: str, lex: Lex) -> tuple[dict, dict]:
    """The confirmed parts written over `base`: (the build, where each part came from)."""
    moves = list(confirmed["moves"])
    moves += [m for m in base["moves"] if to_id(m) not in {to_id(x) for x in moves}][: 4 - len(moves)]
    item = confirmed["item"] or base["item"]
    ability = confirmed["ability"] or base["ability"]
    src = {"moves": "confirmed" if len(confirmed["moves"]) >= 4 else source,
           "item": "confirmed" if confirmed["item"] else source,
           "ability": "confirmed" if confirmed["ability"] else source, "nature": source, "points": source}  # fmt: skip
    return {**plain(base), "item": item, "ability": ability, "moves": moves}, src


def seed_record(card: dict, lex: Lex, dex: Dex) -> tuple[dict, str]:
    """(the record, what its guess was made from): the first candidate whose speed fits the confirmed bounds, else
    the first one Champions Gym accepts."""
    confirmed = confirmed_of(card)
    record = {"battle_id": card["battle_id"], "date": card["date"], "slot": card["slot"],
              "species": card["species"], "brought": card["brought"], "confirmed": confirmed, "builds": [],
              "reviewed_by": None, "updated": today()}  # fmt: skip
    if len(confirmed["moves"]) > 4:
        return record, "more than four moves shown"
    failed: list[str] = []
    valid: list[tuple[dict, dict, str, str]] = []
    for base, source, why in candidates(card):
        build, src = fill(confirmed, {**base, "species": card["species"]}, source, lex)
        b, problems = normalize(build, lex)
        problems = problems or legal([b])[0] if b is not None else problems
        if b is None or problems:
            failed += problems
            continue
        valid.append((b, src, source, why))
        if speed_fits(b, confirmed, dex):
            break
    if not valid:
        return record, "no build: " + (
            "; ".join(dict.fromkeys(failed)) if failed else "no pool, ladder or world build"
        )
    fits = [v for v in valid if speed_fits(v[0], confirmed, dex)]
    b, src, source, why = (fits or valid)[0]
    note = "" if fits else " (its speed is outside the confirmed bounds)"
    record["builds"] = [{"share": 1.0, **b, "source": src, "reason": f"seed: confirmed parts + {why}{note}"}]
    return record, source


def seed(args: argparse.Namespace) -> int:
    lex, dex, store = Lex(), Dex.load(), load_store(args.store)
    cards = load_cards(args.cards)
    made: dict[str, int] = {}
    for key in sorted(cards):
        if key in store["records"]:
            made["already"] = made.get("already", 0) + 1
            continue
        store["records"][key], how = seed_record(cards[key], lex, dex)
        if how.startswith("no build"):
            print(f"{key}: {how}")
            how = "no build"
        made[how] = made.get(how, 0) + 1
    print(json.dumps(made, sort_keys=True))
    if not args.dry_run and write_text(args.store, store_text(store)):
        print(f"wrote {args.store}")
    return 0


def known_source(v: object) -> bool:
    """One of SOURCES, or web:<url> (the page the part came from)."""
    return isinstance(v, str) and (v in SOURCES or (v.startswith("web:") and len(v) > 4))


def build_problems(b: dict, confirmed: dict, lex: Lex) -> tuple[dict | None, list[str]]:
    """A reviewed build normalised, and why it cannot be stored."""
    norm, problems = normalize(b, lex)
    share = b.get("share")
    if not isinstance(share, int | float) or isinstance(share, bool) or not 0 < share <= 1:
        problems.append(f"share {share!r}: a number above 0 and at most 1")
    src = b.get("source")
    if not isinstance(src, dict) or not {"moves", "item", "nature", "points"} <= set(src):
        problems.append(f"source {src!r}: needs moves, item, nature and points")
    elif bad := {k: v for k, v in src.items() if k not in SOURCE_PARTS or not known_source(v)}:
        problems.append(f"source {bad}: parts {', '.join(SOURCE_PARTS)}, each one of {', '.join(SOURCES)}")
    if not isinstance(b.get("reason"), str) or not b["reason"].strip():
        problems.append("reason missing")
    if norm is not None and not agrees(norm, confirmed):
        problems.append(
            f"does not hold the confirmed parts {confirmed['moves']}, {confirmed['item']}, {confirmed['ability']}"
        )
    if norm is not None and to_id(norm["item"]) in {to_id(i) for i in confirmed.get("ruled_out") or []}:
        problems.append(f"item {norm['item']}: the battle ruled it out")
    stone = mega_stone(confirmed, lex)
    if norm is not None and stone and to_id(norm["item"]) != to_id(stone):
        problems.append(f"item {norm['item']}: its confirmed Mega {confirmed['mega']} needs {stone}")
    if norm is None or problems:
        return None, problems
    return {"share": float(share), **norm, "source": dict(src), "reason": b["reason"]}, []


def review(key: str, rec: dict, store: dict, lex: Lex) -> tuple[dict | None, list[str]]:
    """The store record a reviewed record makes, or the reasons it is refused."""
    old = store["records"].get(key)
    if old is None:
        return None, ["not in the store (run seed first)"]
    confirmed = old["confirmed"]  # the store's, from the battle: a reviewed record's own copy is not read
    problems: list[str] = []
    builds = rec.get("builds")
    if not isinstance(builds, list) or not builds:
        return None, [*problems, "no builds"]
    good = []
    for i, b in enumerate(builds):
        if isinstance(
            b, dict
        ):  # a build may leave its record's species out; a part it cites no source for is authored
            b = {
                "species": old["species"],
                **b,
                "source": {**dict.fromkeys(SOURCE_PARTS, "authored"), **(b.get("source") or {})},
            }
        else:
            b = {}
        norm, why = build_problems(b, confirmed, lex)
        problems += [f"build {i}: {w}" for w in why]
        good.append(norm)
    if all(good):
        problems += [f"build {i}: {w}" for i, ws in enumerate(legal([g for g in good if g])) for w in ws]
        total = sum(g["share"] for g in good if g)
        if abs(total - 1.0) > SHARE_EPS:
            problems.append(f"shares sum to {total}, not 1")
    who = rec.get("reviewed_by")
    if not isinstance(who, str) or not who.strip():
        problems.append("reviewed_by missing")
    if problems:
        return None, problems
    ordered = sorted((g for g in good if g), key=lambda g: -g["share"])  # stable: equal shares keep their order
    return {**old, "builds": ordered, "reviewed_by": who, "updated": today()}, []


def merge(args: argparse.Namespace) -> int:
    lex, dex, store = Lex(), Dex.load(), load_store(args.store)
    refused = merged = 0
    for path in args.files:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        records = data.get("records", data) if isinstance(data, dict) else {}
        for key in sorted(records):
            new, problems = review(key, records[key], store, lex)
            if new is None:
                refused += 1
                print(f"refused {key}:\n  " + "\n  ".join(problems))
                continue
            for b in new["builds"]:
                for note in speed_notes(b, new["confirmed"], dex):
                    print(f"note {key}: {note}")
            store["records"][key] = new
            merged += 1
    print(f"merged {merged}, refused {refused}")
    if merged and not args.dry_run and write_text(args.store, store_text(store)):
        print(f"wrote {args.store}")
    return 1 if refused else 0


def gap_list(store: dict) -> dict[str, list[str]]:
    """Species -> the keys of its records without a complete build."""
    out: dict[str, list[str]] = {}
    for key, rec in sorted(store["records"].items()):
        if not any(is_complete(b) for b in rec.get("builds") or []):
            out.setdefault(rec["species"], []).append(key)
    return dict(sorted(out.items()))


def gaps(args: argparse.Namespace) -> int:
    store = load_store(args.store)
    out = gap_list(store)
    unreviewed = sum(r.get("reviewed_by") is None for r in store["records"].values())
    if args.json:
        print(json.dumps({"records": len(store["records"]), "unreviewed": unreviewed, "gaps": out}, indent=1))
        return 0
    print(
        f"{len(store['records'])} records, {unreviewed} not reviewed, {sum(map(len, out.values()))} without a build"
    )
    for species, keys in out.items():
        print(f"  {species}: {len(keys)} ({', '.join(keys[:3])}{', ...' if len(keys) > 3 else ''})")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--store", type=Path, default=STORE)
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("seed", help="records for the cards not yet in the store")
    s.add_argument("--cards", type=Path, default=SWEEP)
    s.add_argument("--dry-run", action="store_true")
    m = sub.add_parser("merge", help="merge reviewed records")
    m.add_argument("files", nargs="+")
    m.add_argument("--dry-run", action="store_true")
    g = sub.add_parser("gaps", help="records without a complete build")
    g.add_argument("--json", action="store_true")
    r = sub.add_parser("refresh", help="rebuild every record's confirmed parts from the current cards")
    r.add_argument("--cards", type=Path, default=SWEEP)
    r.add_argument("--dry-run", action="store_true")
    c = sub.add_parser("conflicts", help="records whose builds contradict their confirmed parts or evidence")
    c.add_argument("--cards", type=Path, default=SWEEP)
    c.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    commands = {"seed": seed, "merge": merge, "gaps": gaps, "refresh": refresh, "conflicts": conflicts}
    return commands[args.command](args)


if __name__ == "__main__":
    sys.exit(main())

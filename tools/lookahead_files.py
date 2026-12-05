"""Write the files Champions Gym's `lookahead` reads for its worlds: assets/sets/lookahead_brings.json (`brings`:
the rate at which each species is brought when shown at preview), from pcsa's preview counts, and
assets/sets/lookahead_builds.json (`builds`: the sets their Pokemon are drawn from, with counts).

    python tools/lookahead_files.py [--check]

Brings are opponent_preview_rates.json's brought rates (smoothed towards 0.5, CG's own rate for a species the
file lacks), by CG species id. Champions Gym refuses a brings file with an unknown species, and the player name
with it: such a species is left out, with its reason printed.

Builds come from the canonical store of Reg M-D builds (assets/sets/builds_md.json) as tools/builds_export.py
writes them: CG's shipped pool, every store build at five pool sets per sighting split by its share, dated, and the
catalog of unseen species (builds_export.py's docstring has the counts). While the store is empty they are the
shipped pool (each set counted as often as the pool holds it) plus the builds pcsa saw on the ladder under Reg M-D
(seen_builds_md.json, kept by tools/seen_builds.py --out), each counted SEEN_WEIGHT times its sightings: lookahead
draws a build in proportion to its count, so a build seen live outweighs one the pool merely lists. Only complete
sets (four moves, item, ability, nature, points) that Champions Gym accepts are taken; the others are printed.
Output is sorted and stable; --check compares the files with what would be written and writes nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import champions_gym as cg

ROOT = Path(__file__).resolve().parents[1]
SETS = ROOT / "assets" / "sets"
BRINGS = SETS / "lookahead_brings.json"
BUILDS = SETS / "lookahead_builds.json"
SEEN = SETS / "seen_builds_md.json"  # sightings since Reg M-D began (2 Dec 2026): used while the store is empty
STORE = SETS / "builds_md.json"  # the canonical store of Reg M-D builds (tools/builds_store.py)
CATALOG = SETS / "catalog_unseen.json"  # sets for species no Reg M-D battle showed
SEEN_WEIGHT = 5  # one live sighting counts as this many pool sets
TEAM = 6  # CG reads teams of six
STATS = ("hp", "atk", "def", "spa", "spd", "spe")


def unknown_species(ids: list[str]) -> set[str]:
    """The ids CG has no species for."""
    text = json.dumps([[{"species": sid}] * TEAM for sid in ids])
    return {ids[i] for i, why in cg.check_teams(text)[1] if "unknown species" in why}


def brings_table(rates: dict) -> tuple[dict[str, float], list[str]]:
    """(species id -> brought rate; the species left out, with why)."""
    species = rates.get("species") or {}
    ids = sorted(species)
    unknown = unknown_species(ids)
    out, dropped = {}, []
    for sid in ids:
        rate = species[sid].get("brought_rate")
        if sid in unknown:
            dropped.append(f"brings {sid}: unknown species")
        elif not isinstance(rate, int | float) or not 0.0 <= rate <= 1.0:
            dropped.append(f"brings {sid}: rate {rate!r} is not between 0 and 1")
        else:
            out[sid] = float(rate)
    return out, dropped


def brings_text(table: dict[str, float]) -> str:
    return json.dumps(table, indent=1, sort_keys=True) + "\n"


def produce(sets_dir: Path = SETS) -> tuple[str, list[str]]:
    """(the brings file's text, what was left out) from opponent_preview_rates.json in `sets_dir`."""
    rates = json.loads((sets_dir / "opponent_preview_rates.json").read_text(encoding="utf-8"))
    brings, dropped = brings_table(rates)
    return brings_text(brings), dropped


def _key(s: dict) -> str:
    return json.dumps(s, sort_keys=True)


def seen_set(b: dict) -> dict | None:
    """A sighting as a teams.json set, or None when it is not complete."""
    moves, points = b.get("moves") or [], b.get("points") or {}
    if (
        len(moves) != 4
        or not b.get("item")
        or not b.get("ability")
        or not b.get("nature")
        or set(points) != set(STATS)
    ):
        return None
    return {"species": b["species"], "item": b["item"], "ability": b["ability"], "nature": b["nature"],
            "evs": {k: int(points[k]) for k in STATS}, "moves": list(moves), "level": 50}  # fmt: skip


def _id(text: str) -> str:
    return "".join(c for c in str(text).lower() if c.isalnum())


def completed(b: dict, pool_sets: dict[str, int]) -> dict | None:
    """An incomplete sighting completed from the species' pool set that agrees with it most (shown moves, then the
    item, then the ability, then the count): what it showed is kept, the rest is the pool set's."""
    shown = [m for m in b.get("moves") or [] if m]
    item, ability = b.get("item") or "", b.get("ability") or ""

    def agree(kv: tuple[str, int]) -> tuple:
        s = json.loads(kv[0])
        have = {_id(m) for m in s["moves"]}
        return (sum(_id(m) in have for m in shown), bool(item) and _id(item) == _id(s["item"]),
                bool(ability) and _id(ability) == _id(s["ability"]), kv[1])  # fmt: skip

    if not pool_sets or len(shown) > 4:
        return None
    s = json.loads(max(sorted(pool_sets.items()), key=agree)[0])
    moves = list(shown) + [m for m in s["moves"] if _id(m) not in {_id(x) for x in shown}][: 4 - len(shown)]
    return (
        {**s, "moves": moves, "item": item or s["item"], "ability": ability or s["ability"]}
        if len(moves) == 4
        else None
    )


def builds_table(pool: list, seen: dict, weight: int = SEEN_WEIGHT) -> tuple[dict[str, list[dict]], list[str]]:
    """(species name -> its sets with counts, most counted first; the sightings left out, with why)."""
    counts: dict[str, dict[str, int]] = {}
    for team in pool:
        for s in team:
            s = {k: v for k, v in s.items() if k != "gender"}
            per = counts.setdefault(s["species"], {})
            per[_key(s)] = per.get(_key(s), 0) + 1
    by_id = {_id(name): name for name in counts}
    only_pool = {name: dict(per) for name, per in counts.items()}  # sightings complete from the pool alone
    dropped = []
    for species, entries in sorted((seen.get("species") or {}).items()):
        for b in entries:
            s = seen_set(b)
            if s is None:
                name = by_id.get(_id(b.get("species") or species))
                s = completed(b, only_pool[name]) if name else None
            if s is None:
                dropped.append(
                    f"builds {species}: incomplete ({b.get('item')}, {len(b.get('moves') or [])} moves) and not in the pool"
                )
                continue
            why = cg.check_teams(json.dumps([[dict(s, gender="M")] * TEAM]))[1]
            if why:
                dropped.append(f"builds {species}: {why[0][1]}")
                continue
            per = counts.setdefault(s["species"], {})
            per[_key(s)] = per.get(_key(s), 0) + weight * int(b.get("count") or 1)
    table = {}
    for species in sorted(counts):
        ranked = sorted(counts[species].items(), key=lambda kv: (-kv[1], kv[0]))
        table[species] = [{**json.loads(k), "count": n} for k, n in ranked]
    return table, dropped


def produce_builds(sets_dir: Path = SETS) -> tuple[str, list[str]]:
    """(the builds file's text, what was left out): from the store in `sets_dir` (tools/builds_export.py), or while
    it has no records, from CG's pool and seen_builds_md.json."""
    store = sets_dir / STORE.name
    if store.is_file() and json.loads(store.read_text(encoding="utf-8")).get("records"):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import builds_export  # noqa: PLC0415  (the store's writer; it loads CG's names)

        return builds_export.lookahead_text(store, sets_dir / CATALOG.name)
    pool = [t["team"] if isinstance(t, dict) else t for t in json.loads(Path(cg.TEAMS).read_text(encoding="utf-8"))]
    path = sets_dir / SEEN.name
    seen = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table, dropped = builds_table(pool, seen)
    return json.dumps(table, indent=1, sort_keys=True) + "\n", dropped


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare the files with what would be written")
    args = ap.parse_args(argv)
    brings, dropped = produce()
    builds, left = produce_builds()
    for line in dropped + left:
        print("left out:", line)
    print(f"{len(json.loads(brings))} bring rates; builds for {len(json.loads(builds))} species")
    files = {BRINGS: brings, BUILDS: builds}
    if args.check:
        stale = [p.name for p, text in files.items() if not p.is_file() or p.read_text(encoding="utf-8") != text]
        print(f"out of date: {', '.join(stale)}" if stale else "current")
        return 1 if stale else 0
    for path, text in files.items():
        path.write_bytes(text.encode("utf-8"))
        print(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Write assets/sets/lookahead_brings.json, the `brings` file the played lookahead player reads (the rate at which
each species is brought when shown at preview), from pcsa's preview counts, and assets/sets/lookahead_builds.json,
a builds table derived from the store for training and the replay tools (play gets its builds through the CG pool
export, not this file).

    python tools/lookahead_files.py [--check]

Brings are opponent_preview_rates.json's brought rates (smoothed towards 0.5, CG's own rate for a species the
file lacks), by CG species id; a species in assets/sets/bring_overrides.json takes the rate given there (the
owner's rules, e.g. Blastoise and Indeedee are taken as brought whenever shown). Champions Gym refuses a brings
file with an unknown species, and the player name with it: such a species is left out, with its reason printed.

Builds come from the canonical store of Reg M-D builds (assets/sets/builds_md.json) as tools/builds_export.py
writes them: CG's shipped pool, every store build at five pool sets per sighting split by its share, dated, and the
catalog of unseen species (builds_export.py's docstring has the counts).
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
STORE = SETS / "builds_md.json"  # the canonical store of Reg M-D builds (tools/builds_store.py)
CATALOG = SETS / "catalog_unseen.json"  # sets for species no Reg M-D battle showed
TEAM = 6  # CG reads teams of six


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
    rules = sets_dir / "bring_overrides.json"  # the owner's rules: a rate set by hand replaces the counted one
    if rules.exists():
        for sid, rate in json.loads(rules.read_text(encoding="utf-8"))["rates"].items():
            if sid in unknown_species([sid]) or not 0.0 <= float(rate) <= 1.0:
                dropped.append(f"bring_overrides {sid}: unknown species or a rate outside 0..1")
            else:
                brings[sid] = float(rate)
    return brings_text(brings), dropped


def produce_builds(sets_dir: Path = SETS) -> tuple[str, list[str]]:
    """(the builds file's text, what was left out) from the store in `sets_dir` (tools/builds_export.py)."""
    store = sets_dir / STORE.name
    if not store.is_file() or not json.loads(store.read_text(encoding="utf-8")).get("records"):
        raise SystemExit(f"{store} has no records: run tools/builds_store.py first")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import builds_export  # noqa: PLC0415  (the store's writer; it loads CG's names)

    return builds_export.lookahead_text(store, sets_dir / CATALOG.name)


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

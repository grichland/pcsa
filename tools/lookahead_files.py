"""Write the file Champions Gym's `lookahead` reads for its worlds' bring rates: assets/sets/lookahead_brings.json
(`brings`: the rate at which each species is brought when shown at preview), from pcsa's preview counts. Their
builds are Champions Gym's own (its shipped teams.json).

    python tools/lookahead_files.py [--check]

Brings are opponent_preview_rates.json's brought rates (smoothed towards 0.5, CG's own rate for a species the
file lacks), by CG species id. Champions Gym refuses a brings file with an unknown species, and the player name
with it: such a species is left out, with its reason printed. Output is sorted and stable; --check compares the
file with what would be written and writes nothing.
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
    return brings_text(brings), dropped


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare the file with what would be written")
    args = ap.parse_args(argv)
    brings, dropped = produce()
    for line in dropped:
        print("left out:", line)
    print(f"{len(json.loads(brings))} bring rates")
    if args.check:
        stale = not BRINGS.is_file() or BRINGS.read_text(encoding="utf-8") != brings
        print(f"out of date: {BRINGS.name}" if stale else "current")
        return 1 if stale else 0
    BRINGS.write_bytes(brings.encode("utf-8"))
    print(f"wrote {BRINGS.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

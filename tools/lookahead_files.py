"""Write the two files Champions Gym's `lookahead` reads for its worlds: assets/sets/lookahead_builds.json
(`builds`: the opposing builds it draws from) and assets/sets/lookahead_brings.json (`brings`: the rate at which
each species is brought when shown at preview), from pcsa's sightings and preview counts.

    python tools/lookahead_files.py [--check]

Builds are pcsa's own catalog (pcsa.network.builds.load_catalog), the table pcsa's guesser draws from before any
evidence: each build seen on the ladder (seen_builds.json) counted by its sightings, and the usage builds of
top_builds.json, which share one sighting's worth per species by ladder score. The usage builds go in because
- without them 45 species of top_builds.json have no build at all, 22 of them shown at live previews (Espeon,
  Aggron, Froslass, Chesnaught, ...; 46 of 5,082 preview places), and lookahead's fixed fill for a species with
  no build is weak: placeholder moves, no item, a neutral nature and no stat points;
- where sightings exist they still decide: a species' usage builds together weigh one sighting, as in pcsa's
  guesser, and 271 of the 618 distinct seen builds are usage builds that were seen again (one build, its weights summed);
- the rare usage builds keep a species covered after reveals: a world whose builds a reveal all excludes falls
  back to the fixed fill.
CG counts are whole numbers: a sighting counts SCALE, a usage build its share of SCALE, at least 1.

Brings are opponent_preview_rates.json's brought rates (smoothed towards 0.5, CG's own rate for a species the
file lacks), by CG species id.

Champions Gym reads a builds file whole: one set it cannot read (an unknown id, no ability, no moves, more than
four moves) refuses the file and the player name with it; so does an unknown species in a brings file. A set it
reads is drawn even when the singles ruleset forbids it (a move the species cannot learn, an ability not its
own). Every set is checked with champions_gym (check_teams: the reader; team_problems: the ruleset, clauses
aside) and one that fails either is left out, with its reason printed. Output is sorted and stable; --check
compares the files with what would be written and writes nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import champions_gym as cg

from pcsa.network.builds import Build, load_catalog
from pcsa.network.evidence import STATS

ROOT = Path(__file__).resolve().parents[1]
SETS = ROOT / "assets" / "sets"
BUILDS = SETS / "lookahead_builds.json"
BRINGS = SETS / "lookahead_brings.json"
SCALE = 100  # one sighting's count
TEAM = 6  # CG reads sets in teams of six


def cg_set(b: Build) -> dict:
    """A catalog build in teams.json's format with its count (CG's `evs` are stat points)."""
    return {"count": max(1, round(b.prior * SCALE)), "item": b.item, "ability": b.ability, "nature": b.nature,
            "evs": dict(zip(STATS, b.points, strict=True)), "moves": list(b.moves)}  # fmt: skip


def set_problems(sets: list[tuple[str, dict]]) -> list[str | None]:
    """Per (species, set): why CG's reader or the singles ruleset refuses it, else None."""
    one = lambda species, s: {**{k: v for k, v in s.items() if k != "count"}, "species": species, "gender": "M"}  # noqa: E731
    text = json.dumps([[one(species, s)] * TEAM for species, s in sets])
    out: list[str | None] = [None] * len(sets)
    for i, why in cg.check_teams(text)[1]:
        out[i] = f"not read: {why}"
    for i, found in enumerate(cg.team_problems(text, cg.DEFAULT_SINGLES_RULESET)):
        bad = sorted({f"{kind} ({what})" for kind, what in found
                      if not kind.startswith("warning") and not kind.endswith("clause")})  # fmt: skip
        if bad and out[i] is None:
            out[i] = "ruleset: " + ", ".join(bad)
    return out


def unknown_species(ids: list[str]) -> set[str]:
    """The ids CG has no species for."""
    text = json.dumps([[{"species": sid}] * TEAM for sid in ids])
    return {ids[i] for i, why in cg.check_teams(text)[1] if "unknown species" in why}


def builds_table(catalog: dict[str, list[Build]]) -> tuple[dict[str, list[dict]], list[str]]:
    """(species id -> its sets, most counted first; the sets left out, with why)."""
    sets = [(species, cg_set(b)) for species in sorted(catalog) for b in catalog[species]]
    out: dict[str, list[dict]] = {}
    dropped = []
    for (species, s), why in zip(sets, set_problems(sets), strict=True):
        if why is None:
            out.setdefault(species, []).append(s)
        else:
            dropped.append(f"build {species} {s['item'] or '-'}/{s['ability'] or '-'}/{'+'.join(s['moves'])}: {why}")
    for rows in out.values():
        rows.sort(key=lambda s: (-s["count"], json.dumps(s, sort_keys=True)))
    return out, dropped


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


def builds_text(table: dict[str, list[dict]]) -> str:
    """One set per line, species in order."""
    blocks = [f" {json.dumps(sp)}: [\n" + ",\n".join(f"  {json.dumps(s, ensure_ascii=False)}" for s in rows) + "\n ]"
              for sp, rows in table.items()]  # fmt: skip
    return "{\n" + ",\n".join(blocks) + "\n}\n"


def brings_text(table: dict[str, float]) -> str:
    return json.dumps(table, indent=1, sort_keys=True) + "\n"


def produce(sets_dir: Path = SETS) -> tuple[str, str, list[str]]:
    """(the builds file's text, the brings file's text, what was left out) from the source files in `sets_dir`."""
    read = lambda name: json.loads((sets_dir / name).read_text(encoding="utf-8"))  # noqa: E731
    builds, left_b = builds_table(load_catalog(read("seen_builds.json"), read("top_builds.json")))
    brings, left_r = brings_table(read("opponent_preview_rates.json"))
    return builds_text(builds), brings_text(brings), left_b + left_r


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare the files with what would be written")
    args = ap.parse_args(argv)
    builds, brings, dropped = produce()
    for line in dropped:
        print("left out:", line)
    table = json.loads(builds)
    print(f"{len(table)} species, {sum(len(v) for v in table.values())} builds; {len(json.loads(brings))} bring rates")
    if args.check:
        stale = [p.name for p, text in ((BUILDS, builds), (BRINGS, brings))
                 if not p.is_file() or p.read_text(encoding="utf-8") != text]  # fmt: skip
        print("out of date: " + ", ".join(stale) if stale else "current")
        return 1 if stale else 0
    for path, text in ((BUILDS, builds), (BRINGS, brings)):
        path.write_bytes(text.encode("utf-8"))
        print(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

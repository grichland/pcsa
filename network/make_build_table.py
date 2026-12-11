"""The table of common sets per species for the heuristic build, counted from CG's shipped pool (cg.TEAMS).

Ids are the observation's: moves and abilities as in the data folder's ids.json, species and items one higher (0 is
pad / unknown, item 1 is "holds nothing"). The wheel carries no names, so the names come from a Champions Gym
checkout's data folder (--data). The table records the pool it was counted from, and
trainer.builds refuses a table whose pool or vocabulary is not the installed gym's: run this again then. A team of the
teams file is a list of six sets or a dated object holding them under "team" (CG 0.9.0.dev9, README "Dated teams").

Run: python make_build_table.py --data <a Champions Gym checkout's data folder>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import champions_gym as cg

HERE = Path(__file__).resolve().parent
POINTS = ("hp", "atk", "def", "spa", "spd", "spe")


def ident(name: str) -> str:
    return "".join(c for c in name.lower() if c.isalnum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True,
                    help="a Champions Gym checkout's data folder (ids.json, species.json), of the installed version")
    seen = HERE / "trainer" / "data" / "teams.json"  # the gym's pool and the teams pcsa met (tools/builds_export.py)
    ap.add_argument("--teams", default=str(seen) if seen.exists() else cg.TEAMS)
    ap.add_argument("--out", default=str(HERE / "trainer" / "data" / "build_table.json"))
    args = ap.parse_args()
    ids = json.loads((Path(args.data) / "ids.json").read_text(encoding="utf-8"))
    dex = json.loads((Path(args.data) / "species.json").read_text(encoding="utf-8"))
    natures = {n: i for i, n in enumerate(cg.NATURES)}
    teams = json.loads(Path(args.teams).read_text(encoding="utf-8"))
    counts: dict[int, dict[tuple, int]] = {}
    for team in teams:
        for m in team["team"] if isinstance(team, dict) else team:
            sp = ident(m["species"])
            item = ident(m.get("item") or "")
            build = (
                tuple(ids["moves"][ident(x)] for x in m["moves"]) + (0,) * (4 - len(m["moves"])),
                ids["items"][item] + 1 if item else 1,
                ids["abilities"][ident(m["ability"])],
                natures[ident(m["nature"])],
                tuple(int(m["evs"].get(k, 0)) for k in POINTS),
                item in dex[sp].get("megas", {}),
            )
            per = counts.setdefault(ids["species"][sp] + 1, {})
            per[build] = per.get(build, 0) + 1
    species = {}
    for sid, per in sorted(counts.items()):
        ranked = sorted(per.items(), key=lambda kv: (-kv[1], kv[0]))  # most common first; ties in a fixed order
        species[str(sid)] = [{"n": n, "moves": list(b[0]), "item": b[1], "ability": b[2], "nature": b[3], "points": list(b[4]), "stone": b[5]}
                             for b, n in ranked]  # fmt: skip
    mega_of = {str(ids["species"][k] + 1): ids["species"][v["megaFrom"]] + 1 for k, v in dex.items() if v.get("isMega") and k in ids["species"]}
    out = {
        "source": {"teams": len(teams), "cg_version": cg.__version__, "vocab": dict(cg.VOCAB),
                   "pool_sha256": hashlib.sha256(Path(args.teams).read_bytes()).hexdigest()},  # builds.Table checks these two
        "species": species,
        "mega_of": mega_of,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    sets = sum(len(v) for v in species.values())
    print(f"{len(teams)} teams -> {len(species)} species, {sets} distinct sets, {len(mega_of)} Mega forms -> {args.out}")


if __name__ == "__main__":
    main()

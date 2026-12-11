"""Bring the STOPGAP dump (assets/game/cg/) up to a Champions Gym checkout's tables: append the rows CG has and the dump
lacks, and take CG's move values (type, category, power, accuracy, PP, priority) where they differ.

    .venv/Scripts/python.exe tools/data/stopgap_append.py --source CG_CHECKOUT [--dry-run]

CG's ids only gain rows (data/ids.json is append-only), so an append keeps every existing row as it is. Sources:
- species: the checkout's data/species.json (stats, types, abilities, forme, Mega stone, weight), names and dex
  numbers from assets/game/species.json; ability and item display names from generated.rs;
- moves, items, abilities: generated.rs (moves: name, type, category, power, accuracy, PP, priority, target, flags).
The header records the checkout's Showdown commit for the appended rows (`appended`); the dump's own pin is unchanged.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cg_tables
from cg_tables import say

ROOT = Path(__file__).resolve().parents[2]
CG_DIR = ROOT / "assets" / "game" / "cg"
OUR_SPECIES = ROOT / "assets" / "game" / "species.json"
TARGETS = {"Self_": "self"}  # generated.rs Target variant -> the dump's spelling (lower camel case otherwise)


def lower_camel(name: str) -> str:
    return TARGETS.get(name, name[:1].lower() + name[1:])


def move_row(line: str) -> dict:
    acc = cg_tables.field(line, "accuracy")
    power = int(cg_tables.field(line, "base_power"))
    category = cg_tables.field(line, "category").removeprefix("Category::").lower()
    flags = sorted(f.lower() for f in re.findall(r"flag::(\w+)", cg_tables.field(line, "flags")))
    return {
        "name": cg_tables.field(line, "name"),
        "type": cg_tables.field(line, "ty").removeprefix("Type::").lower(),
        "category": category,
        "basePower": None if category == "status" else power or 1,  # the dump's notation: 1 = variable power
        "accuracy": 101 if acc == "ACC_ALWAYS" else int(acc),
        "pp": int(cg_tables.field(line, "max_pp")),
        "priority": int(cg_tables.field(line, "priority")),
        "flags": flags,
        "target": lower_camel(cg_tables.field(line, "target").removeprefix("Target::")),
        "champions_table": True,
    }


def species_row(key: str, cg: dict, ours: dict, names: dict[str, dict[str, str]], table: dict) -> dict:
    e, mine = cg[key], ours.get(key, {})
    base = e["baseSpecies"]
    row = {
        "abilities": {slot: names["abilities"][a] for slot, a in e["abilities"].items()},
        "baseSpecies": cg[base]["name"] if base in cg else mine.get("baseSpecies", e["name"]),
        "baseStats": e["baseStats"],
        "evos": [],
        "forme": e["forme"],
        "gender": mine.get("gender", ""),
        "id": key,
        "name": e["name"],
        "num": mine["num"],
        "types": [t.capitalize() for t in e["types"]],
        "weightkg": e["weightkg"],
    }
    if e.get("megaStone"):
        row["requiredItem"] = names["items"][e["megaStone"]]
    formes = [cg[k]["name"] for k in table if k != key and cg[k]["baseSpecies"] == key]
    row["otherFormes"] = formes if not e["forme"] else []
    row["cosmeticFormes"] = []
    return row


def load(kind: str) -> dict:
    return json.loads((CG_DIR / f"{kind}.json").read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True, help="a Champions Gym checkout")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    src = cg_tables.source(cg_tables.generated_rs(args.source))
    names = cg_tables.legal(src)
    cg_species = json.loads((args.source / "data" / "species.json").read_text(encoding="utf-8"))
    commit = json.loads((args.source / "data" / "SOURCE.json").read_text(encoding="utf-8")).get("showdown_commit")
    ours = json.loads(OUR_SPECIES.read_text(encoding="utf-8"))["species"]
    move_lines = {cg_tables.field(line, "id"): line for line in cg_tables.rows(src, "MOVES")[1]}

    changed = {}
    for kind in ("species", "moves", "items", "abilities"):
        data = load(kind)
        table, added, updated = data[kind], [], []
        for key, name in names[kind].items():
            if key in table:
                continue
            if kind == "species":
                table[key] = species_row(key, cg_species, ours, names, names["species"])
            elif kind == "moves":
                table[key] = move_row(move_lines[key])
            else:
                table[key] = {"name": name}
            added.append(key)
        if kind == "species":  # an existing base species that gained a forme lists it
            for key, row in table.items():
                if key in added or row.get("forme") or key not in cg_species:
                    continue
                new = [cg_species[k]["name"] for k in added if cg_species[k]["baseSpecies"] == key]
                if new:
                    row["otherFormes"] = [*row.get("otherFormes", []), *new]
                    updated.append(key)
        if kind == "moves":  # the balance patch: CG's values win over the dump's
            for key, line in move_lines.items():
                if key in added:
                    continue
                fresh = move_row(line)
                fields = ("type", "category", "basePower", "accuracy", "pp", "priority")
                diff = {f: (table[key][f], fresh[f]) for f in fields if table[key][f] != fresh[f]}
                if diff:
                    table[key].update({f: fresh[f] for f in diff})
                    updated.append(f"{key} {diff}")
        if added or updated:
            head = data["_header"]
            head.setdefault("appended", []).append(
                {"showdown_commit": commit, "source": "Champions Gym data/ids.json append (Reg M-D)",
                 "rows": added, "updated": [u.split(" ")[0] for u in updated]}
            )
            changed[kind] = data
        say(kind, "added", len(added), added)
        for u in updated:
            say(" ", kind, "updated", u)
    if not args.dry_run:
        for kind, data in changed.items():
            (CG_DIR / f"{kind}.json").write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

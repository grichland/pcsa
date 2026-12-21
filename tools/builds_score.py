"""Score the builds store's guesses against what later battles revealed: no outside reference needed.
    python tools/builds_score.py [--store FILE] [--min-later N] [--species N]

The store keeps each record's reviewed builds, not the first guess it was seeded with, so a guess cannot be scored
against its own battle (the review already wrote the battle's reveals into it). Instead every guessed part of a
record's top build is scored against the SAME species in battles of LATER days:

- item: of the later records that determined this item (confirmed it, confirmed another item, or ruled it out), the
  share that confirmed it. An item that shows itself (Life Orb, a Mega stone) and one that never does are both
  scored only where the battle could tell.
- ability: of the later records with a confirmed ability, the share with this one. Abilities that announce
  themselves are over-counted among confirmations, so a silent ability (Multiscale) scores low without being wrong.
- move: of the later records with three or more confirmed moves, the share holding this move.

A guess with fewer than --min-later later determinations is not scored. Printed per source tag of the part
(ladder, pool, web, world, authored; confirmed parts are not guesses) and for the most-met species."""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from builds_common import load_store, to_id

MOVES_SHOWN = 3  # confirmed moves at which a record says what the set did not hold


def tag(source) -> str:
    return "web" if str(source).startswith("web") else str(source or "none")


def later_index(records: dict) -> dict[str, list[tuple[str, dict]]]:
    out: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    for rec in records.values():
        out[to_id(rec["species"])].append((rec["date"], rec.get("confirmed") or {}))
    return out


def item_score(item: str, later: list[dict]) -> tuple[int, int]:
    hit = told = 0
    for c in later:
        if c.get("item"):
            told += 1
            hit += to_id(c["item"]) == item
        elif item in {to_id(i) for i in c.get("ruled_out") or []}:
            told += 1
    return hit, told


def ability_score(ability: str, later: list[dict]) -> tuple[int, int]:
    said = [to_id(c["ability"]) for c in later if c.get("ability")]
    return sum(a == ability for a in said), len(said)


def move_score(move: str, later: list[dict]) -> tuple[int, int]:
    full = [{to_id(m) for m in c.get("moves") or []} for c in later if len(c.get("moves") or []) >= MOVES_SHOWN]
    return sum(move in s for s in full), len(full)


def score(records: dict, min_later: int) -> tuple[dict, dict, dict]:
    """(per (part, source tag): [guesses, sum of hit rates], per species the same by part, counts of what was
    left unscored)."""
    index = later_index(records)
    by_source: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0, 0.0])
    by_species: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(lambda: [0, 0.0]))
    skipped: dict[str, int] = defaultdict(int)
    for rec in records.values():
        if not rec.get("builds"):
            continue
        top = max(rec["builds"], key=lambda b: float(b.get("share") or 0.0))
        src = top.get("source") if isinstance(top.get("source"), dict) else {}
        confirmed = rec.get("confirmed") or {}
        later = [c for d, c in index[to_id(rec["species"])] if d > rec["date"]]
        shown = {to_id(m) for m in confirmed.get("moves") or []}
        guesses = []
        if not confirmed.get("item"):
            guesses.append(("item", tag(src.get("item")), item_score(to_id(top["item"]), later)))
        if not confirmed.get("ability"):
            guesses.append(("ability", tag(src.get("ability")), ability_score(to_id(top["ability"]), later)))
        for m in top.get("moves") or []:
            if to_id(m) not in shown:
                guesses.append(("move", tag(src.get("moves")), move_score(to_id(m), later)))
        for part, source, (hit, told) in guesses:
            if told < min_later:
                skipped[part] += 1
                continue
            for cell in (by_source[part, source], by_species[rec["species"]][part]):
                cell[0] += 1
                cell[1] += hit / told
    return by_source, by_species, skipped


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", type=Path, default=None)
    ap.add_argument("--min-later", type=int, default=3, help="later determinations a guess needs to be scored")
    ap.add_argument("--species", type=int, default=25, help="how many of the most-met species to list")
    a = ap.parse_args(argv)
    records = load_store(a.store)["records"] if a.store else load_store()["records"]
    by_source, by_species, skipped = score(records, a.min_later)
    print(f"{len(records)} records; a guess is scored against later days' battles of the same species "
          f"(at least {a.min_later} determinations). Not scored: {dict(skipped)}")  # fmt: skip
    print("\nBy the guessed part's source: how often later battles held the guess")
    print(f"{'part':8} {'source':9} {'guesses':>8} {'held later':>11}")
    for (part, source), (n, total) in sorted(by_source.items(), key=lambda kv: (kv[0][0], -kv[1][0])):
        print(f"{part:8} {source:9} {n:8d} {total / n:10.1%}")
    met: dict[str, int] = defaultdict(int)
    for rec in records.values():
        met[rec["species"]] += 1
    print(f"\nThe {a.species} most-met species: guesses scored and how often later battles held them")
    print(f"{'species':16} {'met':>5} {'item':>14} {'ability':>14} {'move':>14}")
    for name in sorted(met, key=lambda s: -met[s])[: a.species]:
        cells = []
        for part in ("item", "ability", "move"):
            n, total = by_species[name][part]
            cells.append(f"{total / n:6.1%} of {n:4d}" if n else f"{'-':>14}")
        print(f"{name:16} {met[name]:5d} {cells[0]:>14} {cells[1]:>14} {cells[2]:>14}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

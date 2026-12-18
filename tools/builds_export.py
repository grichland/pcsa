"""Write every file made from the canonical store of Reg M-D builds and the catalog of unseen species.
    uv run python tools/builds_export.py [--check]
Writes lookahead_builds.json (pool sets at POOL_SCALE, each sighting at SEEN_WEIGHT pool sets split by share),
training's teams files, exports/cg-pool/ and the team layer. No team weights: CG decides weights and sampling. Builds
CG refuses are left out and printed; --check compares and writes nothing."""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import builds_teams
import builds_teams_o
import champions_gym as cg
from builds_common import (
    CATALOG,
    ROOT,
    SETS,
    STORE,
    TEAM,
    Lex,
    is_complete,
    json_text,
    legal,
    load_catalog,
    load_store,
    members,
    normalize,
    pool_teams,
    to_id,
    to_teams_set,
    write_text,
)

BUILDS = SETS / "lookahead_builds.json"
TRAIN = ROOT / "network" / "trainer" / "data"
EXPORTS = ROOT / "exports" / "cg-pool"
POOL_SCALE = 10  # one pool set
SEEN_WEIGHT = 5  # one sighting weighs this many pool sets
PER_SIGHTING = SEEN_WEIGHT * POOL_SCALE
SOURCE = "pcsa-ladder"


def apportion(shares: list[float], total: int = PER_SIGHTING) -> list[int]:
    """Whole counts in proportion to `shares` that sum to `total` (largest remainders; ties to the first)."""
    s = sum(shares)
    exact = [total * x / s for x in shares]
    out = [int(x) for x in exact]
    for i in sorted(range(len(exact)), key=lambda i: (-(exact[i] - out[i]), i))[: total - sum(out)]:
        out[i] += 1
    return out


def _set_key(s: dict) -> str:
    return json.dumps(s, sort_keys=True, ensure_ascii=False)


class Table:
    """lookahead's builds table: per species, (set, count per sighting or None for undated) -> count and dates."""

    def __init__(self) -> None:
        self.rows: dict[str, dict[tuple[str, int | None], dict]] = collections.defaultdict(dict)

    def add(self, s: dict, count: int, day: str | None = None, per: int | None = None) -> None:
        row = self.rows[s["species"]].setdefault((_set_key(s), per), {"count": 0, "dates": []})
        row["count"] += count
        if day is not None:
            row["dates"].append(day)

    def json(self) -> dict[str, list[dict]]:
        out = {}
        for species in sorted(self.rows):
            entries = []
            for (key, per), row in self.rows[species].items():
                dated = {"dates": sorted(row["dates"])} if row["dates"] else {}
                entries.append((-row["count"], key, per or 0, {**json.loads(key), "count": row["count"], **dated}))
            out[species] = [e[3] for e in sorted(entries, key=lambda e: e[:3])]
        return out


def checked(builds: list[dict], lex: Lex, what: list[str]) -> tuple[list[dict | None], list[str]]:
    """Each build normalised, or None with why it is left out (incomplete, unknown names, refused by CG)."""
    norm: list[dict | None] = []
    dropped = []
    for b, label in zip(builds, what, strict=True):
        n, problems = normalize(b, lex) if is_complete(b) else (None, ["incomplete" if b else "no build"])
        norm.append(n)
        dropped += [f"{label}: {p}" for p in problems]
    verdicts = iter(legal([n for n in norm if n is not None]))
    for i, n in enumerate(norm):
        if n is not None and (why := next(verdicts)):
            dropped.append(f"{what[i]}: {why[0]}")
            norm[i] = None
    return norm, dropped


OPGG_WEIGHT = 3  # live sightings first, op.gg teams second, CG's original pool last


def pool_weight(team: Any) -> int:
    """How many plain pool teams a pool team counts as: an op.gg team (source "opgg")
    takes OPGG_WEIGHT, whatever weight CG's own table gives it; every other pool team 1. A sighting stays at 5."""
    return OPGG_WEIGHT if isinstance(team, dict) and team.get("source") == "opgg" else 1


def lookahead_table(pool: list, store: dict, catalog: dict, lex: Lex) -> tuple[dict, list[str]]:
    """(lookahead's builds table, what was left out)."""
    table = Table()
    for team in pool:
        for s in members(team):
            table.add({k: v for k, v in s.items() if k != "gender"}, POOL_SCALE * pool_weight(team))
    flat = [(key, b) for key, rec in sorted(store["records"].items()) for b in rec.get("builds") or []]
    norm, dropped = checked([b for _, b in flat], lex, [f"store {key}" for key, _ in flat])
    ok = {id(b): n for (_, b), n in zip(flat, norm, strict=True) if n is not None}
    for _key, rec in sorted(store["records"].items()):
        if not rec.get("brought"):  # a preview member never sent in showed nothing of its build: no sighting
            continue
        builds = [b for b in rec.get("builds") or [] if id(b) in ok]
        for b, n in zip(builds, apportion([float(b["share"]) for b in builds]) if builds else [], strict=True):
            if n:
                table.add(to_teams_set(ok[id(b)], gender=False), n, rec["date"], per=n)
    sets = [(name, s) for name, entries in sorted((catalog.get("species") or {}).items()) for s in entries]
    norm, more = checked([{**s, "species": s.get("species") or name} for name, s in sets], lex,
                         [f"catalog {name}" for name, _ in sets])  # fmt: skip
    for n in norm:
        if n is not None:
            table.add(to_teams_set(n, gender=False), POOL_SCALE)
    return table.json(), dropped + more


def item_clause_pick(recs: list[dict]) -> list[int] | None:
    """Which build of each record a team takes: the choice with the largest total share whose six items all differ
    (the Item Clause; ties to the earlier builds). A record without builds takes 0; None when no choice is legal."""
    # Per record only its best build of each item can be in the answer, and a branch that cannot beat the best
    # found so far is cut: trying every combination took hours once records held 30 builds (18 Dec 2026).
    options: list[list[tuple[int, str | None, float]]] = []
    for r in recs:
        held: dict[str, tuple[int, str | None, float]] = {}
        for i, b in enumerate(r.get("builds") or []):
            item, share = to_id(b.get("item")), float(b["share"])
            if item not in held or share > held[item][2] + 1e-9:
                held[item] = (i, item, share)
        options.append(sorted(held.values()) or [(0, None, 0.0)])
    reach = [0.0] * (len(options) + 1)  # the largest total share the records from k on can still add
    for k in range(len(options) - 1, -1, -1):
        reach[k] = reach[k + 1] + max(share for _, _, share in options[k])
    best: list[int] | None = None
    best_score = -1.0
    choice: list[int] = []
    used: set[str] = set()

    def walk(k: int, score: float) -> None:
        nonlocal best, best_score
        if score + reach[k] <= best_score + 1e-9:
            return
        if k == len(options):
            best, best_score = list(choice), score
            return
        for i, item, share in options[k]:
            if item is None:
                choice.append(i)
                walk(k + 1, score + share)
                choice.pop()
            elif item not in used:
                used.add(item)
                choice.append(i)
                walk(k + 1, score + share)
                choice.pop()
                used.discard(item)

    walk(0, 0.0)
    return best


def ladder_teams(store: dict, lex: Lex) -> tuple[list[dict], list[str]]:
    """(one dated team per battle whose six members all have a build, the battles left out and why)."""
    by_battle: dict[str, list[dict]] = collections.defaultdict(list)
    for rec in store["records"].values():
        by_battle[rec["battle_id"]].append(rec)
    teams, left = [], []
    for bid in sorted(by_battle, key=lambda b: (by_battle[b][0]["date"], b)):
        recs = sorted(by_battle[bid], key=lambda r: r.get("slot", 0))
        pick = item_clause_pick(recs)
        if pick is None:
            left.append(f"{bid}: no choice of builds holds six different items (Item Clause)")
            continue
        tops = [(r["builds"][i] if r.get("builds") else {}) for r, i in zip(recs, pick, strict=True)]
        norm, why = checked(tops, lex, [r["species"] for r in recs])
        if len(recs) != TEAM or why:
            left.append(f"{bid}: " + ("; ".join(why) if why else f"{len(recs)} members"))
            continue
        teams.append({"date": recs[0]["date"], "source": SOURCE, "id": bid,
                      "team": [to_teams_set(n) for n in norm if n is not None]})  # fmt: skip
    return teams, left


def markdown(day: str, teams: list[dict], store: dict) -> str:
    lines = [f"# Reg M-D ladder teams of {day}", "",
             "Generated by tools/builds_export.py from assets/sets/builds_md.json (do not edit): each battle's six,",
             "the highest-share build of each, with what the battle confirmed and where the other parts came from.",
             ""]  # fmt: skip
    for team in teams:
        lines += [f"## {team['id']}", "",
                  "| Pokémon | brought | item | ability | nature | points | moves | confirmed | sources | reviewed |",
                  "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        recs = sorted(
            (r for r in store["records"].values() if r["battle_id"] == team["id"]), key=lambda r: r.get("slot", 0)
        )
        for s, rec in zip(team["team"], recs, strict=True):
            lines.append(_row(s, rec))
        lines.append("")
    return "\n".join(lines)


def _row(s: dict, rec: dict) -> str:
    c = rec["confirmed"]
    same = (b for b in rec["builds"] if to_id(b["item"]) == to_id(s["item"]) and b["moves"] == s["moves"])
    b = next(same, rec["builds"][0])  # the build the team took (item_clause_pick), for its sources
    shown = [f"moves {', '.join(c['moves'])}" if c["moves"] else "",
             f"item {c['item']} ({c['item_how']})" if c["item"] else "", f"ability {c['ability']}" if c["ability"] else "",
             f"Mega {c['mega']}" if c["mega"] else "",
             f"speed {c['speed']['min_speed'] or '?'}..{c['speed']['max_speed'] or '?'}"
             if c["speed"]["min_speed"] or c["speed"]["max_speed"] else ""]  # fmt: skip
    sources = ", ".join(f"{k} {v}" for k, v in b["source"].items())
    points = "/".join(str(s["evs"][k]) for k in ("hp", "atk", "def", "spa", "spd", "spe"))
    share = f" ({b['share']:.0%} of {len(rec['builds'])})" if len(rec["builds"]) > 1 else ""
    return (f"| {s['species']} | {'yes' if rec['brought'] else 'no'} | {s['item']} | {s['ability']} | {s['nature']} | "
            f"{points} | {', '.join(s['moves'])} | {'; '.join(x for x in shown if x) or '-'} | {sources}{share} | "
            f"{rec.get('reviewed_by') or 'not yet'} |")  # fmt: skip


def cg_pool(store: dict) -> list:
    """CG's shipped pool without the ladder teams pcsa handed it (exports/cg-pool):
    the store already holds those battles, at their sighting weight; counting them again would double them."""
    ours = {rec["battle_id"] for rec in store["records"].values()}
    mine = lambda t: t.get("source") == SOURCE or t.get("id") in ours  # noqa: E731
    return [t for t in pool_teams() if not (isinstance(t, dict) and mine(t))]


def lookahead_text(store_path: Path = STORE, catalog_path: Path = CATALOG) -> tuple[str, list[str]]:
    """(lookahead_builds.json's text, what was left out) from the store, the catalog and CG's pool."""
    store = load_store(store_path)
    table, dropped = lookahead_table(cg_pool(store), store, load_catalog(catalog_path), Lex())
    return json.dumps(table, indent=1, sort_keys=True, ensure_ascii=False) + "\n", dropped


def produce() -> tuple[dict[Path, str], list[str]]:
    """Every generated file's text, and what was left out."""
    lex, store = Lex(), load_store()
    doc, teams_md = builds_teams.teams_text(store, lex)  # the team layer, before anything is written
    builds, dropped = lookahead_text()
    teams, left = ladder_teams(store, lex)
    pool = cg_pool(store)
    accepted, errors = cg.check_teams(json.dumps(pool + teams))
    if errors or accepted != len(pool) + len(teams):
        raise SystemExit(f"Champions Gym refuses the teams file: {errors[:3]}")
    files = {BUILDS: builds, TRAIN / "seen_teams.json": json_text(teams),
             TRAIN / "teams.json": json.dumps(pool + teams, ensure_ascii=False, separators=(",", ":")) + "\n"}  # fmt: skip
    o_text, o_notes, _ = builds_teams_o.o_files(doc, store, lex)
    files |= {builds_teams.TEAMS: teams_md, TRAIN / "seen_teams_o.json": o_text}
    by_day: dict[str, list[dict]] = collections.defaultdict(list)
    for t in teams:
        by_day[t["date"]].append(t)
    for day, day_teams in sorted(by_day.items()):
        files[EXPORTS / f"{day}.json"] = json_text(day_teams)
        files[EXPORTS / f"{day}.md"] = markdown(day, day_teams, store)
    return files, dropped + [f"team {x}" for x in left] + [f"O {x}" for x in o_notes]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare the files with what would be written")
    args = ap.parse_args(argv)
    files, dropped = produce()
    for line in dropped:
        print("left out:", line)
    orphans = sorted((set(EXPORTS.glob("*.json")) | set(EXPORTS.glob("*.md"))) - set(files))
    if args.check:
        stale = [p for p, text in files.items() if not p.is_file() or p.read_text(encoding="utf-8") != text]
        stale += orphans
        print("out of date: " + ", ".join(str(p.relative_to(ROOT)) for p in stale) if stale else "current")
        return 1 if stale else 0
    for path in orphans:
        path.unlink()
        print(f"removed {path.relative_to(ROOT)}")
    for path, text in files.items():
        if write_text(path, text):
            print(f"wrote {path.relative_to(ROOT)}")
            if path.name == "teams.json":
                print("  teams.json changed: run network/make_build_table.py --data <Champions Gym's data folder>")
    return 0


if __name__ == "__main__":
    sys.exit(main())

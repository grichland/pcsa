"""The opposing-team layer of the builds sweep: one entry per distinct opposing team met in Reg M-D.

    uv run python tools/builds_teams.py build|show    # write assets/sets/teams_md.json | print the teams

A team is its six preview species, plus "~2"... when the same six contradict an earlier team (another confirmed item,
ability or Mega, or an item ruled out there). Entries hold members, battles and stats; no weights."""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from builds_common import ROOT, SETS, Lex, agrees, identity, json_text, load_cards, load_store, to_id, write_text
from builds_teams_battles import MAX_BROUGHT, battle_folders, read_battle, ruled_out

TEAMS = SETS / "teams_md.json"
RUNS = ROOT / "output" / "runs"
SCHEMA = "pcsa-teams-md/1"
NOTE = ("the opposing teams of every Reg M-D battle in assets/sets/builds_md.json.gz, one entry per distinct team "
        "(the same six met again without contradicting confirmed parts or ruled-out items is one team); generated "
        "by tools/builds_teams.py, do not edit")  # fmt: skip
Ruled = dict[str, list[str]]  # species id -> the items a battle ruled out (display names)
FACTS = (
    "run",
    "our_team",
    "outcome",
    "outcome_source",
    "rating_before",
    "turns",
)  # what a battle row keeps of its folder


def confirmed_of(rec: dict) -> dict:
    """A store record's confirmed moves, item, ability and Mega form, as ids."""
    c = rec.get("confirmed") or {}
    return {"moves": [to_id(m) for m in c.get("moves") or []], "item": to_id(c.get("item")) or None,
            "ability": to_id(c.get("ability")) or None, "mega": to_id(c.get("mega")) or None}  # fmt: skip


def _ids(items: list[str] | None) -> set[str]:
    return {to_id(i) for i in items or []}


def contradicts(acc: dict[str, dict], recs: list[dict], ruled: Ruled) -> bool:
    """Whether one battle's records and ruled-out items contradict a team's accumulated parts (by species id)."""
    for rec in recs:
        sp, c = rec["_sid"], confirmed_of(rec)
        have = acc.get(sp)
        if have is None:
            continue
        if any(have[k] and c[k] and have[k] != c[k] for k in ("item", "ability", "mega")):
            return True
        if len(set(have["moves"]) | set(c["moves"])) > 4:
            return True
        if have["item"] in _ids(ruled.get(sp)) or c["item"] in have["ruled_out"]:
            return True
    # Item Clause: an item this battle confirmed on one member, already confirmed on another member of the team
    held = {v["item"]: sp for sp, v in acc.items() if v["item"]}
    return any(c["item"] and held.get(c["item"], rec["_sid"]) != rec["_sid"] for rec in recs for c in [confirmed_of(rec)])


def accumulate(acc: dict[str, dict], recs: list[dict], ruled: Ruled | None = None) -> None:
    for rec in recs:
        c = confirmed_of(rec)
        have = acc.setdefault(
            rec["_sid"], {"moves": [], "item": None, "ability": None, "mega": None, "ruled_out": set()}
        )
        have["moves"] += [m for m in c["moves"] if m not in have["moves"]]
        for k in ("item", "ability", "mega"):
            have[k] = have[k] or c[k]
        have["ruled_out"] |= _ids((ruled or {}).get(rec["_sid"]))


def store_battles(store: dict) -> dict[str, list[dict]]:
    """battle id -> its records in preview order, each with `_key` (store key) and `_sid` (species id)."""
    out: dict[str, list[dict]] = collections.defaultdict(list)
    for key, rec in store["records"].items():
        out[rec["battle_id"]].append({**rec, "_key": key, "_sid": key.split("/", 1)[1]})
    return {bid: sorted(recs, key=lambda r: r.get("slot", 0)) for bid, recs in out.items()}


def group(battles: dict[str, list[dict]], ruled: dict[str, Ruled]) -> list[tuple[str, list[str]]]:
    """(fingerprint, battle ids oldest first) per distinct team; `ruled`: battle id -> its ruled-out items."""
    clusters: dict[tuple, list[tuple[dict, list[str]]]] = collections.defaultdict(list)
    for bid in sorted(battles, key=lambda b: (battles[b][0]["date"], b)):
        recs, mine = battles[bid], ruled.get(bid) or {}
        six = tuple(sorted(r["_sid"] for r in recs))
        for acc, ids in clusters[six]:
            if not contradicts(acc, recs, mine):
                accumulate(acc, recs, mine)
                ids.append(bid)
                break
        else:
            acc: dict[str, dict] = {}
            accumulate(acc, recs, mine)
            clusters[six].append((acc, [bid]))
    out = []
    for six, teams in clusters.items():
        for n, (_, ids) in enumerate(teams, 1):
            out.append(("-".join(six) + ("" if n == 1 else f"~{n}"), ids))
    return sorted(out, key=lambda t: (battles[t[1][0]][0]["date"], t[1][0]))


def stats_of(battles: list[dict]) -> dict:
    outcomes = collections.Counter(b["outcome"] for b in battles)
    return {"appearances": len(battles), "wins": outcomes["win"], "losses": outcomes["loss"],
            "forfeits": outcomes["opponent_forfeit"], "first": battles[0]["date"], "last": battles[-1]["date"]}  # fmt: skip


def shown_of(recs: list[dict]) -> dict:
    """The confirmed parts of a member's records together, as ids (moves, item, ability, mega)."""
    acc: dict[str, dict] = {}
    accumulate(acc, [{**rec, "_sid": "x"} for rec in recs])
    return {k: acc["x"][k] for k in ("moves", "item", "ability", "mega")}


def merge_member(recs: list[dict], ruled: list[set[str]] | None = None) -> tuple[list[dict], list[dict], list[str]]:
    """(one member's builds, shares summing to 1; the records whose confirmed parts all of them hold; notes). `recs`:
    its store records oldest first; `ruled`: the item ids each one's battle ruled out. Builds come from the records
    that brought it (all when none did), less those with an item another battle ruled out; equal sets are merged."""
    ruled = ruled or [set() for _ in recs]
    source = [i for i, r in enumerate(recs) if r.get("brought")] or list(range(len(recs)))
    shown = shown_of(recs)
    pooled: dict[tuple, dict] = {}
    for i in source:
        others = set().union(*(x for j, x in enumerate(ruled) if j != i))
        for b in recs[i].get("builds") or []:
            if to_id(b.get("item")) not in others:
                row = pooled.setdefault(identity(b), {**b, "share": 0.0})
                row["share"] += float(b["share"]) / len(source)
    kept = [b for b in pooled.values() if agrees(b, shown)]
    basis, notes = recs, []
    if not kept:
        last = recs[source[-1]]
        basis, kept = [last], [dict(b) for b in last.get("builds") or []]
        notes.append(
            f"{last['species']}: no build holds every battle's confirmed parts and items; kept {last['_key']}"
        )
    total = sum(float(b["share"]) for b in kept) or 1.0
    builds = [{**b, "share": float(b["share"]) / total} for b in kept]
    builds.sort(key=lambda b: (-b["share"], json.dumps(identity(b))))
    return builds, basis, notes


def _old_battles(old: dict | None) -> dict[str, dict]:
    """battle id -> what teams_md.json said of it, its brought and lead as species ids."""
    out = {}
    for team in (old or {}).get("teams") or []:
        sids = [to_id(m["records"][0].split("/", 1)[1]) for m in team["members"]]
        for b in team["battles"]:
            lead = sids[b["lead"]] if b.get("lead") is not None else None
            out[b["battle_id"]] = {**b, "brought": [sids[i] for i in b.get("brought") or []], "lead": lead}
    return out


def battle_entry(recs: list[dict], info: dict | None, old: dict | None, ruled: Ruled | None) -> dict:
    """One battle of a team, its brought and lead as species ids: from its folder, else teams_md.json, else the
    store (the members it marks brought, in preview order, no lead). `ruled`: the battle's ruled-out items from
    its cards (None when it has none: then teams_md.json's)."""
    bid = recs[0]["battle_id"]
    stored = [r["_sid"] for r in recs if r.get("brought")][:MAX_BROUGHT]
    if info is not None:
        brought = info["brought"] if info["preview"] else stored
        lead = info["brought"][0] if info["preview"] and info["brought"] else None
        base = {k: info[k] for k in FACTS}
    elif old is not None:
        brought, lead = old["brought"], old["lead"]
        base = {k: old.get(k) for k in FACTS}
    else:
        brought, lead = stored, None
        base = {k: None for k in FACTS} | {"outcome": "unknown"}
    if ruled is None:
        ruled = (old or {}).get("ruled_out") or {}
    return {"battle_id": bid, "date": recs[0]["date"], **base, "brought": brought, "lead": lead,
            "ruled_out": dict(sorted(ruled.items()))}  # fmt: skip


def ruled_items(rows: list[dict], sid: str) -> list[set[str]]:
    """Per battle of a team, the item ids it ruled out for one species."""
    return [_ids((b.get("ruled_out") or {}).get(sid)) for b in rows]


def team_entry(fp: str, ids: list[str], battles: dict[str, list[dict]], entries: dict[str, dict]) -> dict:
    """A team of teams_md.json from its battles (oldest first)."""
    order = [r["_sid"] for r in battles[ids[0]]]
    slot = {sid: i for i, sid in enumerate(order)}
    rows = []
    for bid in ids:
        e = entries[bid]
        rows.append({**e, "preview": [slot[r["_sid"]] for r in battles[bid]],
                     "brought": [slot[s] for s in e["brought"] if s in slot],
                     "lead": slot.get(e["lead"]) if e["lead"] else None})  # fmt: skip
    members, notes = [], []
    for sid in order:
        recs = [next(r for r in battles[bid] if r["_sid"] == sid) for bid in ids]
        notes += merge_member(recs, ruled_items(rows, sid))[2]
        members.append({"species": recs[0]["species"], "records": [r["_key"] for r in recs],
                        "confirmed": shown_of(recs)})  # fmt: skip
    return {"id": fp, "stats": stats_of(rows), "members": members, "battles": rows, "notes": notes}


def build_doc(store: dict, lex, runs: Path = RUNS, old: dict | None = None, cards: dict | None = None) -> dict:
    """teams_md.json's content from the store, the battle folders under `runs`, the previous file `old` and the
    evidence cards (by key)."""
    battles = store_battles(store)
    folders = battle_folders(runs) if runs.is_dir() else {}
    before = _old_battles(old)
    rules = ruled_out(cards or {})
    entries = {}
    for bid, recs in battles.items():
        info = read_battle(bid, *folders[bid], lex) if bid in folders else None
        entries[bid] = battle_entry(recs, info, before.get(bid), rules.get(bid))
    ruled = {bid: e["ruled_out"] for bid, e in entries.items()}
    teams = [team_entry(fp, ids, battles, entries) for fp, ids in group(battles, ruled)]
    return {"schema": SCHEMA, "note": NOTE, "teams": teams}


def load_teams(path: Path = TEAMS) -> dict | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != SCHEMA:
        raise SystemExit(f"{path}: schema {data.get('schema')!r}, not {SCHEMA}")
    return data


def teams_text(store: dict | None = None, lex: Lex | None = None, runs: Path = RUNS) -> tuple[dict, str]:
    """(teams_md.json's content, its text) from the store, the battle folders, the previous file and the cards."""
    doc = build_doc(store if store is not None else load_store(), lex or Lex(), runs, load_teams(), load_cards())
    return doc, json_text(doc)


def show(doc: dict) -> None:
    """The teams met more than once, by appearances then the last date (most and latest first), with their stats and
    battles; then every team's notes."""
    teams = doc["teams"]
    n = sum(t["stats"]["appearances"] for t in teams)
    print(f"{len(teams)} distinct teams in {n} battles")
    again = [t for t in teams if t["stats"]["appearances"] > 1]
    print(f"{len(again)} met more than once:")
    for t in sorted(again, key=lambda t: (-t["stats"]["appearances"], _desc(t["stats"]["last"]), t["id"])):
        s = t["stats"]
        print(f"  {t['id']}  {s['appearances']}x W{s['wins']} L{s['losses']} F{s['forfeits']} "
              f"first {s['first']} last {s['last']}")  # fmt: skip
        for b in t["battles"]:
            print(
                f"    {b['battle_id']} {b['date']} {b['outcome']} vs {b['our_team']} brought {b['brought']} lead {b['lead']}"
            )
    for t in teams:
        for note in t["notes"]:
            print(f"note {t['id']}: {note}")


def _desc(day: str) -> tuple[int, ...]:
    """An ISO date as a key that sorts the latest first."""
    return tuple(-int(x) for x in day.split("-"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("command", choices=("build", "show"))
    args = ap.parse_args(argv)
    if args.command == "show":
        doc = load_teams()
        if doc is None:
            raise SystemExit(f"no {TEAMS.relative_to(ROOT)}: run build first")
        show(doc)
        return 0
    doc, text = teams_text()
    print(f"wrote {TEAMS.relative_to(ROOT)}" if write_text(TEAMS, text) else f"{TEAMS.relative_to(ROOT)} current")
    show(doc)
    return 0


if __name__ == "__main__":
    sys.exit(main())

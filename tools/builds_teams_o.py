"""Training's teams with build alternatives (docs/cg-requests-lookahead.md, section O, as agreed with CG on 5 Dec
2026), from the team layer (tools/builds_teams.py, assets/sets/teams_md.json) and the store. Not run on its own:
tools/builds_export.py writes the files.

- network/trainer/data/seen_teams_o.json: one object per distinct opposing team,
  {"date": its last battle's day, "source": "pcsa-ladder", "id": fingerprint,
  "battles": [{"battle", "date", "outcome", "our_team", "rating"}] (rating: ours before it),
  "brings": [{"battle", "brought": [member indexes], "lead": member index or null}] (battles with a known bring),
  "team": [six members in teams_md.json's order: {"species", "builds": [{teams.json set, "share"}], "confirmed"}]}.
  No weights: pcsa sends the facts, CG alone decides weights, recency and sampling. A member's builds are builds_teams.merge_member's (the battles that brought it pooled,
  only builds holding every confirmed part and no ruled-out item), each checked by Champions Gym (cg.check_teams on
  six copies); shares sum to 1. `confirmed` (display names) is what every alternative holds: the parts of the
  records the builds came from. An alternative whose item no choice of the other members' builds leaves free (the
  Item Clause: six different items) is dropped, so every alternative is part of some legal joint choice. A team
  with no such choice at all is left out.
"""

from __future__ import annotations

import json

import champions_gym as cg
from builds_common import TEAM, Lex, agrees, json_text, normalize, to_id, to_teams_set
from builds_teams import merge_member, ruled_items, store_battles

SOURCE = "pcsa-ladder"
ROUND = 6


def has_distinct(items: list[set[str]]) -> bool:
    """Whether one item per member can be chosen with all items different (bipartite matching)."""
    owner: dict[str, int] = {}

    def place(i: int, seen: set[str]) -> bool:
        for x in sorted(items[i]):
            if x in seen:
                continue
            seen.add(x)
            if x not in owner or place(owner[x], seen):
                owner[x] = i
                return True
        return False

    return all(place(i, set()) for i in range(len(items)))


def usable_items(items: list[set[str]]) -> list[set[str]]:
    """Per member, the items that belong to some choice of six different items (empty sets when there is none)."""
    if not has_distinct(items):
        return [set() for _ in items]
    out = []
    for i, mine in enumerate(items):
        ok = set()
        for x in mine:
            rest = [{x} if j == i else s - {x} for j, s in enumerate(items)]
            if has_distinct(rest):
                ok.add(x)
        out.append(ok)
    return out


def shares(values: list[float]) -> list[float]:
    """`values` scaled to sum to 1, rounded, the remainder on the largest."""
    total = sum(values)
    out = [round(v / total, ROUND) for v in values]
    top = max(range(len(out)), key=lambda i: (out[i], -i))
    out[top] = round(out[top] + 1.0 - sum(out), ROUND)
    return out


def alternatives(recs: list[dict], lex: Lex, ruled: list[set[str]]) -> tuple[list[dict], dict, list[str]]:
    """(one member's alternatives as teams.json sets with "share", unchecked by CG; the confirmed parts every one
    of them holds, as display names; notes)."""
    builds, basis, notes = merge_member(recs, ruled)
    sets: dict[str, dict] = {}
    for b in builds:
        n, problems = normalize(b, lex)
        if n is None:
            notes.append(f"{recs[0]['species']}: left out a build: {'; '.join(problems)}")
            continue
        s = to_teams_set(n)
        row = sets.setdefault(json.dumps(s, sort_keys=True), {**s, "share": 0.0})
        row["share"] += float(b["share"])
    moves: list[str] = []
    for r in basis:
        moves += [m for m in r["confirmed"].get("moves") or [] if m not in moves]
    item = next((r["confirmed"]["item"] for r in basis if r["confirmed"].get("item")), None)
    ability = next((r["confirmed"]["ability"] for r in basis if r["confirmed"].get("ability")), None)
    return list(sets.values()), {"moves": moves, "item": item, "ability": ability}, notes


def refused(sets: list[dict]) -> set[int]:
    """Indexes of the sets Champions Gym refuses as a team of six copies."""
    if not sets:
        return set()
    bare = [{k: v for k, v in s.items() if k != "share"} for s in sets]
    _, errors = cg.check_teams(json.dumps([[s] * TEAM for s in bare]))
    return {int(i) for i, _ in errors}


def o_team(team: dict, battles: dict[str, list[dict]], lex: Lex) -> tuple[dict | None, list[str], int]:
    """(the team's O object or None when no legal joint choice exists, notes, members that lost alternatives to
    Champions Gym or the Item Clause)."""
    ids = [b["battle_id"] for b in team["battles"]]
    members, notes = [], []
    for m in team["members"]:
        sid = m["records"][0].split("/", 1)[1]
        recs = [next(r for r in battles[bid] if r["_sid"] == sid) for bid in ids]
        alts, shown, why = alternatives(recs, lex, ruled_items(team["battles"], sid))
        if any(not agrees(b, shown) for b in alts):  # never expected: merge_member's builds hold their basis
            why.append(f"{m['species']}: left out the builds missing a confirmed part")
            alts = [b for b in alts if agrees(b, shown)]
        members.append({"species": m["species"], "builds": alts, "confirmed": shown})
        notes += why
    flat = [b for m in members for b in m["builds"]]
    bad = {id(flat[i]) for i in refused(flat)}
    legal = [[b for b in m["builds"] if id(b) not in bad] for m in members]
    usable = usable_items([{to_id(b["item"]) for b in alts} for alts in legal])
    touched = 0
    for m, alts, ok in zip(members, legal, usable, strict=True):
        kept = [b for b in alts if to_id(b["item"]) in ok]
        if len(kept) < len(m["builds"]):
            touched += 1
            clause = sorted({b["item"] for b in alts if b not in kept})
            notes.append(f"{m['species']}: left out {len(m['builds']) - len(alts)} build(s) CG refused, "
                         f"{len(alts) - len(kept)} the Item Clause rules out ({', '.join(clause) or '-'})")  # fmt: skip
        split = shares([b["share"] for b in kept]) if kept else []
        m["builds"] = [{**b, "share": x} for b, x in zip(kept, split, strict=True)]
    if any(not m["builds"] for m in members):
        return None, [*notes, "no choice of builds holds six different items: team left out"], touched
    facts = [{"battle": b["battle_id"], "date": b["date"], "outcome": b["outcome"], "our_team": b["our_team"],
              "rating": b["rating_before"]} for b in team["battles"]]  # fmt: skip
    brings = [{"battle": b["battle_id"], "brought": b["brought"], "lead": b["lead"]}
              for b in team["battles"] if b["brought"]]  # fmt: skip
    return {"date": team["stats"]["last"], "source": SOURCE, "id": team["id"], "battles": facts, "brings": brings,
            "team": members}, notes, touched  # fmt: skip


def o_teams(doc: dict, store: dict, lex: Lex) -> tuple[list[dict], list[str], int]:
    """(seen_teams_o.json's teams, notes, members that lost alternatives to CG or the Item Clause)."""
    battles = store_battles(store)
    out, notes, touched = [], [], 0
    for team in doc["teams"]:
        obj, why, n = o_team(team, battles, lex)
        touched += n
        notes += [f"{team['id']}: {w}" for w in why]
        if obj is not None:
            out.append(obj)
    return out, notes, touched


def o_files(doc: dict, store: dict, lex: Lex) -> tuple[str, list[str], int]:
    """(seen_teams_o.json's text, notes, members that lost alternatives)."""
    teams, notes, touched = o_teams(doc, store, lex)
    return json_text(teams), notes, touched

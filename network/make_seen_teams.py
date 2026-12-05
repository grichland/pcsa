"""Teams of the opponents pcsa met on the ladder, with plausible complete builds, for training to play with.

For every battle under ..\\output\\runs (by default the runs whose folder names start with --since), the battle's
recorded messages to Champions Gym (battle-N/cg-messages.jsonl) are replayed through the gym's lookahead player
with pcsa's bring rates (depth 1: only its worlds are wanted). At the last decision that searched, each world holds
a complete build for every member of that world's three of theirs (CG 0.9.0.dev6 and later: four moves, item,
ability, nature, points; exact pool builds, builds matched by function to what the battle revealed, or generated).
Per species of their preview, the build carried by the most world weight is kept; a species no world held takes
the gym's most common pool build for it. A battle whose six cannot all be filled is left out.

Writes trainer/data/seen_teams.json (only these teams) and trainer/data/teams.json (the gym's shipped pool, then
these teams), the teams file training plays from (trainer.league.LeagueConfig.teams). Each ladder team is a dated
object {"date", "source": "pcsa-ladder", "id": battle id, "team": [six sets]} (CG 0.9.0.dev9). Run
make_build_table.py afterwards: the heuristic build table is counted from that same file.

tools/builds_export.py writes the same two files from the canonical store of reviewed builds
(assets/sets/builds_md.json) and is the files' usual writer; this script's replay (`replay`) feeds
tools/builds_cards.py the worlds of a battle whose recorded replies carry none.

Run: python make_seen_teams.py [--since 20261204] [--runs ..\\output\\runs]
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import sys
from pathlib import Path

import champions_gym as cg
from champions_gym.live import load_player

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "src"))

from pcsa.cg.serve import Server  # noqa: E402

DATA = HERE / "trainer" / "data"
POINTS = ("hp", "atk", "def", "spa", "spd", "spe")
PLAYER = "lookahead@depth=1,worlds=5,blend=0.5,rules=1,onemega=1,unseen=1"


def ident(text: str) -> str:
    return "".join(c for c in str(text).lower() if c.isalnum())


def pool_common() -> dict[str, dict]:
    """The gym's most common pool set per species id."""
    counts: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for team in json.loads(Path(cg.TEAMS).read_text(encoding="utf-8")):
        for m in team["team"] if isinstance(team, dict) else team:  # CG 0.9.0.dev11: dated team objects too
            counts[ident(m["species"])][json.dumps(m, sort_keys=True)] += 1
    return {sp: json.loads(c.most_common(1)[0][0]) for sp, c in counts.items()}


def world_set(m: dict) -> dict | None:
    """A world member as a teams-file set, or None when it is not complete."""
    moves, points = m.get("moves") or [], m.get("points")
    if len(moves) != 4 or not m.get("item") or not m.get("ability") or not m.get("nature") or not points:
        return None
    return {"species": m["mon"], "item": m["item"], "ability": m["ability"], "nature": m["nature"],
            "evs": dict(zip(POINTS, points, strict=True)), "moves": list(moves), "level": 50, "gender": "M"}  # fmt: skip


def replay(battle: Path, brings: str) -> tuple[list[str], dict | None]:
    """(their preview six as ids, the last search notes) of one battle replayed through the player."""
    return replay_with_id(battle, brings)[:2]


def replay_with_id(battle: Path, brings: str) -> tuple[list[str], dict | None, str]:
    """replay, and the battle's id."""
    server = Server(load_player(PLAYER, {"brings": brings}))
    preview, last, bid = [], None, ""
    for line in (battle / "cg-messages.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("dir") != "sent":
            continue
        msg = row["message"]
        if msg.get("type") == "battle_start":
            preview = [ident(s) for s in msg.get("opp_preview") or []]
            bid = str(msg.get("battle") or "")
        reply = server.handle(msg)
        search = ((reply or {}).get("notes") or {}).get("search") if isinstance(reply, dict) else None
        if search and search.get("worlds"):
            last = search
    return preview, last, bid


def team_of(preview: list[str], search: dict | None, common: dict[str, dict]) -> tuple[list[dict] | None, dict]:
    """Their six with a set each (heaviest world build, else the pool's), and where each came from."""
    weight: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for world in (search or {}).get("worlds") or []:
        for m in world.get("three") or []:
            s = world_set(m)
            if s is not None:
                weight[ident(m["mon"])][json.dumps(s, sort_keys=True)] += float(world.get("weight") or 0.0)
    team, source = [], {}
    for sp in preview:
        if weight.get(sp):
            team.append(json.loads(weight[sp].most_common(1)[0][0]))
            source[sp] = "world"
        elif sp in common:
            team.append({**common[sp], "species": common[sp]["species"]})
            source[sp] = "pool"
        else:
            return None, {**source, sp: "missing"}
    return team, source


def loads(teams: list[list[dict]]) -> bool:
    """The gym takes these teams (its reader and the singles ruleset)."""
    path = DATA / "_check_teams.json"
    path.write_text(json.dumps(teams), encoding="utf-8")
    try:
        cg.BatchEnv(str(path), 2, seed=1)
        return True
    except Exception as error:  # noqa: BLE001 (the gym's reason is printed)
        print(f"  refused: {error}")
        return False
    finally:
        path.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(REPO / "output" / "runs"))
    ap.add_argument("--since", default="20261204", help="run folders whose names start at or after this")
    ap.add_argument("--brings", default=str(REPO / "assets" / "sets" / "lookahead_brings.json"))
    args = ap.parse_args()
    common = pool_common()
    teams, made = [], collections.Counter()
    for run in sorted(glob.glob(str(Path(args.runs) / "*-run"))):
        if Path(run).name[: len(args.since)] < args.since:
            continue
        for battle in sorted(Path(run).glob("battle-*")):
            if not (battle / "cg-messages.jsonl").exists():
                continue
            preview, search, bid = replay_with_id(battle, Path(args.brings).as_posix())
            if len(preview) != 6:
                made["no preview"] += 1
                continue
            team, source = team_of(preview, search, common)
            if team is None or not loads([team, team]):
                made["left out"] += 1
                print(f"{Path(run).name}/{battle.name}: left out {source}")
                continue
            teams.append(
                {"date": f"{bid[:4]}-{bid[4:6]}-{bid[6:8]}", "source": "pcsa-ladder", "id": bid, "team": team}
            )
            made["teams"] += 1
            made.update(source.values())
            print(f"{Path(run).name}/{battle.name}: {', '.join(f'{sp}:{how}' for sp, how in source.items())}")
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "seen_teams.json").write_text(json.dumps(teams, indent=1), encoding="utf-8")
    ours = {t["id"] for t in teams}  # from dev11 CG's pool holds the ladder teams pcsa handed over: once is enough
    pool = [
        t
        for t in json.loads(Path(cg.TEAMS).read_text(encoding="utf-8"))
        if not (isinstance(t, dict) and t.get("id") in ours)
    ]
    merged = pool + teams
    if not loads(merged):
        raise SystemExit("the gym refused the merged teams file")
    (DATA / "teams.json").write_text(json.dumps(merged), encoding="utf-8")
    print(json.dumps(dict(made)), f"-> {DATA / 'seen_teams.json'} and {DATA / 'teams.json'} ({len(merged)} teams)")


if __name__ == "__main__":
    main()

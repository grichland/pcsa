"""The teams file for training against the clone: the ladder teams pcsa met (trainer/data/seen_teams_o.json, with
their recorded brings and build alternatives), then our own team as the file's last team.

    python make_clone_teams.py [--run <a run folder of output/runs>] [--out trainer/data/clone_teams.json]

Our team is read from the newest battle's `battle_start` message to Champions Gym (cg-messages.jsonl), so it is the
team on the phone as last played. The league gives the last team to the learner's seat (--agent-teams 1)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import champions_gym as cg

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "output" / "runs"
LADDER = HERE / "trainer" / "data" / "seen_teams_o.json"
OUT = HERE / "trainer" / "data" / "clone_teams.json"


def own_team(run: Path | None) -> tuple[list[dict], str]:
    """(the six sets of the newest battle_start under `run` or all runs, the battle folder they came from)."""
    folders = sorted((run or RUNS).glob("battle-*" if run else "*-run/battle-*"), key=lambda p: p.stat().st_mtime, reverse=True)
    for folder in folders:
        log = folder / "cg-messages.jsonl"
        if not log.exists():
            continue
        with open(log, encoding="utf-8") as fh:
            for line in fh:
                message = json.loads(line).get("message") or {}
                if message.get("type") == "battle_start" and message.get("own_team"):
                    return message["own_team"], str(folder.relative_to(RUNS))
    raise SystemExit("no battle_start with our team found")


def as_set(mon: dict) -> dict:
    """A battle_start set in the teams file's form."""
    return {"species": mon["species"], "item": mon["item"], "ability": mon["ability"], "nature": mon["nature"],
            "evs": dict(mon["points"]), "moves": list(mon["moves"]), "level": 50, "gender": "M"}  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    ladder = json.loads(LADDER.read_text(encoding="utf-8"))
    ours, where = own_team(a.run)
    team = {"date": where[:4] + "-" + where[4:6] + "-" + where[6:8], "source": "pcsa-own", "id": "own:" + "-".join(sorted(m["species"] for m in ours)),
            "team": [as_set(m) for m in ours]}  # fmt: skip
    a.out.write_text(json.dumps([*ladder, team]), encoding="utf-8")
    env = cg.BatchEnv(str(a.out), 2, seed=1, threads=1)
    index = [int(i) for i in env.team_file_index]
    if index[-1] != len(ladder):
        raise SystemExit(f"Champions Gym did not take our team: {[e for e in env.team_errors if e[0] == len(ladder)]}")
    print(json.dumps({"wrote": str(a.out), "ladder_teams": len(ladder), "accepted": len(index), "dropped": len(ladder) + 1 - len(index),
                      "own_team": [m["species"] for m in ours], "from": where}))  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

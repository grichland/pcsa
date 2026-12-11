"""Search random teams by play: rounds of games, the best tenth by win rate kept each round.

    python team_search.py                       10,000 random teams, three rounds of 100,000 games, the best 10
    python team_search.py --teams 1000 --games 10000 --name trial

The owner, 7 Dec 2026: run 100k random games, pick the top 10% of teams by win rate, twice more down to the top
0.1%, then the top 10 by win rate.

A random team: six different species drawn uniformly from the species of Champions Gym's pool (which holds the
ladder teams pcsa met, op.gg's and CG's own), each with one of its known sets drawn uniformly, six different items,
legal under regmd-singles. Every game seats a candidate (seat 0, CG's `tower` picks its three) against a team pcsa
met on the Reg M-D ladder (trainer\\data\\seen_teams_o.json, drawn uniformly, with the three they brought when
seen). Both seats are played greedily by the network, each seeing the other's true build.

A round's games fall on its teams at random, so the teams are ranked by (wins + 1) / (games + 2): the win rate,
held toward a half while a team has few games. Writes runs\\team_search\\<name>\\ (candidates.json, round-N.json,
top.json) and can go on after a finished round.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import champions_gym as cg  # noqa: E402
from champions_gym import neural  # noqa: E402
from trainer import train  # noqa: E402
from trainer.policy import Stage2Policy  # noqa: E402

from pcsa.common.config import load_config  # noqa: E402

RULESET = "regmd-singles"
LADDER = HERE / "trainer" / "data" / "seen_teams_o.json"


def played_checkpoint() -> Path:
    """The checkpoint the live player plays: cg.player_args.scorer_args.checkpoint in config/agent.yaml."""
    cg_cfg = load_config(HERE.parent / "config" / "agent.yaml", environ={}).agent.cg
    return HERE.parent / cg_cfg.player_args["scorer_args"]["checkpoint"]


def known_sets() -> dict[str, list[dict]]:
    """Species -> its different sets in CG's pool (plain members and every build alternative)."""
    out: dict[str, dict[str, dict]] = {}
    for team in json.loads(Path(cg.TEAMS).read_text(encoding="utf-8")):
        for member in team["team"] if isinstance(team, dict) else team:
            for s in member.get("builds") or [member]:
                s = {k: v for k, v in s.items() if k != "share"}
                out.setdefault(s["species"], {})[json.dumps(s, sort_keys=True)] = s
    return {sp: list(sets.values()) for sp, sets in sorted(out.items())}


def random_teams(n: int, seed: int) -> list[dict]:
    """`n` different legal random teams, as team objects with ids r00000..."""
    sets, rng = known_sets(), np.random.default_rng(seed)
    species, teams, seen = list(sets), [], set()
    while len(teams) < n:
        batch = []
        for _ in range(2 * (n - len(teams)) + 16):
            picked = [sets[species[i]][rng.integers(len(sets[species[i]]))]
                      for i in rng.choice(len(species), 6, replace=False)]  # fmt: skip
            key = tuple(sorted(json.dumps(s, sort_keys=True) for s in picked))
            if len({s["item"] for s in picked}) == 6 and key not in seen:
                seen.add(key)
                batch.append(picked)
        problems = cg.team_problems(json.dumps(batch), RULESET)
        for team, bad in zip(batch, problems, strict=True):
            if len(teams) < n and not any(not kind.startswith("warning") for kind, _ in bad):
                teams.append({"id": f"r{len(teams):05d}", "source": "random", "team": team})
    return teams


def play_round(net, pool: Path, candidates: list[int], ladder: list[int], count: int, games: int, a) -> dict[int, list]:
    """`games` games, a candidate (file index) in seat 0 against a ladder team. -> file index -> [wins, games, turns]."""
    w_agent, w_other = np.zeros(count), np.zeros(count)
    w_agent[candidates], w_other[ladder] = 1.0, 1.0
    n = min(a.envs, games)
    env = cg.BatchEnv(str(pool), n, seed=a.seed, threads=a.threads, agent_seat=0, replace_before_rows=True, ruleset=RULESET,
                      team_weights=(w_agent.tolist(), w_other.tolist()), picker=("tower", "observed:tower"))  # fmt: skip
    if env.team_errors:
        raise SystemExit(f"teams refused: {env.team_errors[:5]}")
    file_index = np.asarray(env.team_file_index)
    policy = Stage2Policy(net=net, device=a.device, threads=a.torch_threads, builds="given")
    policy.reset(list(range(2 * n)))
    quota = np.asarray([games // n + (1 if g < games % n else 0) for g in range(n)])
    counted, acts = np.zeros(n, np.int64), np.zeros(n, np.int64)
    tally: dict[int, list] = {i: [0.0, 0, 0] for i in candidates}
    t0 = last = time.perf_counter()
    while (counted < quota).any():
        obs = env.observe_tensors(oracle=True)
        mask, seat = np.asarray(obs.mask).astype(bool), np.asarray(obs.seat).astype(np.int64)
        live = np.flatnonzero(counted < quota)
        acts[:] = mask.argmax(-1)  # slots that played their share idle on the first legal action
        out = policy.decide(neural.take(obs, live.tolist()), (2 * live + seat[live]).tolist())
        acts[live] = np.where(mask[live], out["scores"].numpy(), -np.inf).argmax(-1)
        env.act(acts)
        r = env.results()
        ended = np.flatnonzero(np.asarray(r.done))
        if len(ended):
            ids = np.asarray(env.ended_teams().team_ids)
            for g in ended:
                if counted[g] < quota[g]:
                    row, w = tally[int(file_index[ids[g, 0]])], int(r.winner[g])
                    row[0] += 1.0 if w == 0 else 0.5 if w < 0 else 0.0
                    row[1] += 1
                    row[2] += int(r.turns[g])
                    counted[g] += 1
            policy.reset([2 * int(g) + s for g in ended for s in (0, 1)])
        if time.perf_counter() - last > 60:
            last = time.perf_counter()
            print(f"  {int(counted.sum())}/{games} games, {last - t0:.0f} s", flush=True)
    return tally


def rate(row: list) -> float:
    return (row[0] + 1.0) / (row[1] + 2.0)


def plain(team: list[dict]) -> list[dict]:
    """Each member as one set: of the build alternatives, the likeliest choice whose six items all differ."""
    options = [m.get("builds") or [m] for m in team]
    combos = (c for c in itertools.product(*options) if len({b["item"] for b in c}) == len(c))
    best = max(combos, key=lambda c: math.prod(b.get("share", 1.0) for b in c), default=None)
    best = best or [max(o, key=lambda b: b.get("share", 1.0)) for o in options]
    return [{k: v for k, v in b.items() if k != "share"} for b in best]


def megas(team: list[dict]) -> int:
    return sum(1 for s in plain(team) if s["item"].endswith("ite") or s["item"].endswith("ite X") or s["item"].endswith("ite Y"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", choices=("random", "ladder"), default="random",
                    help="ladder: the candidates are the ladder teams themselves (the owner, 7 Dec 2026)")
    ap.add_argument("--teams", type=int, default=10_000, help="random teams to start with")
    ap.add_argument("--games", type=int, default=100_000, help="games per round")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--keep", type=float, default=0.1, help="the share of teams a round keeps")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--checkpoint", type=Path, help="default: the played checkpoint (config/agent.yaml)")
    ap.add_argument("--name", default="random")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--envs", type=int, default=512)
    ap.add_argument("--threads", type=int, default=8, help="the games' threads")
    ap.add_argument("--torch-threads", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    out = HERE / "runs" / "team_search" / a.name
    out.mkdir(parents=True, exist_ok=True)
    cand_path, pool = out / "candidates.json", out / "pool.json"
    ladder = json.loads(LADDER.read_text(encoding="utf-8"))
    if a.candidates == "ladder":
        teams, total = ladder, len(ladder)
        pool.write_text(json.dumps(ladder), encoding="utf-8")
        ladder_at = list(range(len(ladder)))
    else:
        if not cand_path.exists():
            cand_path.write_text(json.dumps(random_teams(a.teams, a.seed)), encoding="utf-8")
        teams = json.loads(cand_path.read_text(encoding="utf-8"))
        pool.write_text(json.dumps(teams + ladder), encoding="utf-8")
        ladder_at, total = list(range(len(teams), len(teams) + len(ladder))), len(teams) + len(ladder)
    a.checkpoint = a.checkpoint or played_checkpoint()
    net, _ = train.load(str(a.checkpoint), a.device)
    alive = list(range(len(teams)))
    print(f"{len(teams)} {a.candidates} teams against {len(ladder)} ladder teams, {a.checkpoint.name}", flush=True)
    for rnd in range(1, a.rounds + 1):
        path = out / f"round-{rnd}.json"
        if path.exists():
            alive = json.loads(path.read_text(encoding="utf-8"))["kept"]
            continue
        began = time.time()
        a.seed += 1
        tally = play_round(net, pool, alive, ladder_at, total, a.games, a)
        order = sorted(alive, key=lambda i: (-rate(tally[i]), -tally[i][1], i))
        last = rnd == a.rounds
        kept = order[: a.top if last else max(a.top, round(len(order) * a.keep))]
        played = [tally[i][1] for i in alive]
        report = {"round": rnd, "teams": len(alive), "games": int(sum(played)), "seconds": round(time.time() - began, 1),
                  "games_per_team": [int(min(played)), round(float(np.mean(played)), 1), int(max(played))],
                  "win_rate_all": round(sum(tally[i][0] for i in alive) / max(sum(played), 1), 4),
                  "win_rate_cut": round(tally[kept[-1]][0] / max(tally[kept[-1]][1], 1), 4),
                  "kept": kept, "tally": {str(i): tally[i] for i in order}}  # fmt: skip
        path.write_text(json.dumps(report), encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items() if k not in ("kept", "tally")}), flush=True)
        alive = kept
    final = json.loads((out / f"round-{a.rounds}.json").read_text(encoding="utf-8"))
    top = [{"rank": k + 1, "id": teams[i]["id"], "wins": final["tally"][str(i)][0], "games": final["tally"][str(i)][1],
            "win_rate": round(final["tally"][str(i)][0] / max(final["tally"][str(i)][1], 1), 4),
            "mean_turns": round(final["tally"][str(i)][2] / max(final["tally"][str(i)][1], 1), 1),
            "mega_stones": megas(teams[i]["team"]), "team": plain(teams[i]["team"])} for k, i in enumerate(final["kept"][: a.top])]  # fmt: skip
    (out / "top.json").write_text(json.dumps(top, indent=1), encoding="utf-8")
    for t in top:
        print(t["rank"], t["id"], t["win_rate"], t["games"], t["mean_turns"], [s["species"] for s in t["team"]], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

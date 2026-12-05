"""The network against a built-in player, with true builds or with heuristic builds: the same loop and the same
policy code, only the fill differs. The gap between the two is the cost of guessing.

True builds cannot go through `champions_gym.neural.evaluate` (it shows the policy the player's view only), so the
loop is here; with heuristic builds it plays what `champions_gym.neural.evaluate` plays.
"""

from __future__ import annotations

import math
import time

import numpy as np

import champions_gym as cg
from champions_gym import neural
from pcsa.network.scorer import model
from pcsa.network.scorer.contract import ACTIONS
from trainer.policy import Stage2Policy


def play(net: model.Net, opponent: str = "tower", games: int = 200, builds: str = "true", device: str = "cpu", seed: int = 0,
         envs: int = 128, threads: int = 8, live_order: bool = True, time_limit_s: float | None = None, teams: str | None = None) -> dict:  # fmt: skip
    """Greedy play in `games` games, seats balanced, each slot an equal share. `builds`: "true" or "heuristic".
    -> win rate with its standard error sqrt(p(1-p)/n), and the policy's counts."""
    if builds not in ("true", "heuristic"):
        raise ValueError("builds: 'true' or 'heuristic'")
    n = max(1, min(envs, games))
    quota = [games // n + (1 if g < games % n else 0) for g in range(n)]
    seats = np.arange(n) % 2
    env = cg.BatchEnv(teams, n, seed=seed, threads=threads, agent_seat=seats.tolist(), replace_before_rows=live_order)
    policy = Stage2Policy(net=net, device=device, builds="given" if builds == "true" else "heuristic")
    policy.reset(list(range(n)))
    counted = np.zeros(n, np.int64)
    wins = losses = ties = truncated = decisions = 0
    turns = []
    acts = np.zeros(n, np.int64)
    t0 = time.perf_counter()
    stopped = False

    class Battles:
        def __init__(self, idx):
            self.idx = idx

        def __getitem__(self, j):
            return env.battle(int(self.idx[j]))

    while (counted < quota).any():
        if time_limit_s is not None and time.perf_counter() - t0 > time_limit_s:
            stopped = True
            break
        obs = env.observe_tensors(oracle=True) if builds == "true" else env.observe_tensors()
        mask = np.asarray(obs.mask).astype(bool)
        ours = np.flatnonzero((np.asarray(obs.seat) == seats) & (counted < quota))
        idle = np.flatnonzero((np.asarray(obs.seat) == seats) & (counted >= quota))
        acts[idle] = mask[idle].argmax(-1)
        if len(ours):
            out = policy.decide(neural.take(obs, ours.tolist()), ours.tolist(), Battles(ours))
            scores = out["scores"].numpy()
            acts[ours] = np.where(mask[ours], scores, -np.inf).argmax(-1)
            decisions += len(ours)
        env.act(acts, opponent=opponent)
        r = env.results()
        ended = np.flatnonzero(np.asarray(r.done))
        for g in ended:
            if counted[g] < quota[g]:
                w = int(r.winner[g])
                truncated += int(bool(r.truncated[g]))
                wins, losses, ties = wins + (w == seats[g]), losses + (w == 1 - seats[g]), ties + (w < 0)
                turns.append(int(r.turns[g]))
                counted[g] += 1
        if len(ended):
            policy.reset(ended.tolist())
    played = wins + losses + ties
    p = (wins + 0.5 * ties) / max(played, 1)
    secs = time.perf_counter() - t0
    return {
        "opponent": opponent, "builds": builds, "games": int(played), "wins": int(wins), "losses": int(losses), "ties": int(ties),
        "truncated": int(truncated), "win_rate": round(p, 4), "margin": round(math.sqrt(p * (1 - p) / max(played, 1)), 4),
        "mean_turns": round(float(np.mean(turns)) if turns else 0.0, 2), "decisions": int(decisions), "seconds": round(secs, 1),
        "decisions_per_s": round(decisions / max(secs, 1e-9), 1), "stopped_early": stopped, "policy": dict(policy.counts),
        "actions": ACTIONS,
    }  # fmt: skip

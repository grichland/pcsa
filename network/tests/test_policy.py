"""The player adapter: the heuristic build, the cache rebuilt when the guess changes, and CG's own evaluate."""

import numpy as np
import torch

import champions_gym as cg
from champions_gym import neural
from pcsa.network.scorer import model
from trainer import builds
from pcsa.network.scorer.contract import INPUTS
from trainer.policy import Stage2Policy


def _fresh_cache(policy: Stage2Policy, slot: int) -> model.Cache:
    """The cache of a slot from a fresh pass over its kept decisions, all observed with its current guess."""
    rows = [policy._observed(b, policy.guess[slot], v)[0] for b, v in policy.hist[slot]]
    hist = {k: np.stack([r[k] for r in rows]) for k in INPUTS}
    mem = model.Cache(policy.net, 1)
    model.replay(policy.net, mem, [0], [hist])
    return mem


def test_rebuilt_cache_equals_a_fresh_pass_and_an_unchanged_guess_recomputes_nothing(net):
    n = 6
    env = cg.BatchEnv(cg.TEAMS, n, seed=4, replace_before_rows=True, agent_seat=[g % 2 for g in range(n)])
    policy = Stage2Policy(net=net, builds="heuristic")
    policy.reset(list(range(n)))
    seats = np.arange(n) % 2
    changed = unchanged = checked = 0
    for _ in range(140):
        obs = env.observe_tensors()
        acts = np.asarray(obs.mask).argmax(-1)
        for g in np.flatnonzero(np.asarray(obs.seat) == seats):
            g = int(g)
            before, old, earlier = policy.counts["replayed"], policy.guess.get(g), len(policy.hist.get(g, ()))
            out = policy.decide(neural.take(obs, [g]), [g], [env.battle(g)])
            new = policy.guess[g]
            if earlier and old != new:  # the guess changed: every earlier decision was passed through again
                assert policy.counts["replayed"] == before + earlier
                changed += 1
            else:  # the same guess (or a first decision): nothing was recomputed
                assert policy.counts["replayed"] == before
                unchanged += earlier > 0
            fresh = _fresh_cache(policy, g)
            k = int(fresh.count[0])
            assert k == int(policy.cache.count[g]) == earlier + 1
            held = min(k, fresh.size)
            assert torch.allclose(policy.cache.tokens[g, :held], fresh.tokens[0, :held], atol=1e-5)
            # and the answer is the one a single pass over the game gives with that guess
            rows = [policy._observed(b, new, v)[0] for b, v in policy.hist[g]]
            batch = {key: torch.from_numpy(np.stack([r[key] for r in rows])) for key in INPUTS}
            with torch.no_grad():
                whole = net(batch, seq=torch.arange(len(rows))[None])
            assert abs(float(whole["value"][-1]) - float(out["value"][0])) < 1e-4
            checked += 1
            scores = out["scores"][0].numpy()
            acts[g] = int(np.where(np.asarray(obs.mask[g]).astype(bool), scores, -np.inf).argmax())
        env.act(acts, opponent="tower")
        ended = np.flatnonzero(np.asarray(env.results().done)).tolist()
        if ended:
            policy.reset(ended)
    assert changed > 10 and unchanged > 10 and checked > 60, (changed, unchanged, checked)


def test_guess_is_well_formed(lay):
    table = builds.BuildTable()
    env = cg.BatchEnv(cg.TEAMS, 32, seed=8, replace_before_rows=True)
    fallbacks = decisions = 0
    for _ in range(30):
        view = env.observe_tensors()
        vs = builds.views(view, lay)
        guesses = [table.guess(v) for v in vs]
        for v, guess in zip(vs, guesses, strict=True):
            slots = [s.slot for s in guess]
            assert len(set(slots)) == 3 and all(0 <= s < 6 for s in slots)
            assert all(i in slots for i in np.flatnonzero(v.seen))  # a Pokemon already seen keeps its slot
            for s in guess:
                assert len(s.moves) == 4 and len(s.points) == 6 and sum(s.points) <= 66
        filled = env.observe_tensors(opp_sets=table.opp_sets(guesses, vs))
        assert (filled.rows[:, 3:, :] != -1).any() and not (filled.row_ids[:, 3:, lay.id_species] == 0).any()  # three full rows
        fallbacks += int(np.asarray(env.last_opp_sets_fallbacks).sum())
        decisions += len(vs)
        env.act(env.builtin_actions("tower"))
    assert fallbacks / decisions < 0.3


def test_runs_inside_champions_gym_evaluate(net):
    policy = Stage2Policy(net=net, builds="heuristic")
    r = neural.evaluate(policy, opponent="tower", games=12, seed=1, threads=1, batch=6)
    assert r.games == 12 and r.fallbacks == 0  # the shell never had to fall back on tower
    assert policy.counts["decisions"] > 50 and policy.counts["rebuilds"] > 0

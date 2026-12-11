"""A copy of a game played with the same actions reproduces the original; with a seed of its own it is the same
game wherever it is restored."""

import numpy as np

import champions_gym as cg

N = 12


def _original():
    """Tower plays N games; from a turn of each: its copy, the actions asked afterwards, the result."""
    env = cg.BatchEnv(cg.TEAMS, N, seed=7, replace_before_rows=True)
    snaps, rec, ended = {}, {g: [] for g in range(N)}, {}
    for step in range(600):
        seat, kind = (np.asarray(x) for x in env.pending())
        acts = np.asarray(env.builtin_actions("tower"))
        for g in range(N):
            if g in ended:
                continue
            if g not in snaps and step >= 6 and kind[g] == cg.KIND_TURN and seat[g] == 0:
                snaps[g] = env.snapshot(g, views=True)
            if g in snaps:
                rec[g].append((int(seat[g]), int(acts[g])))
        env.act(acts)
        r = env.results()
        for g in np.flatnonzero(np.asarray(r.done)):
            if g in snaps and g not in ended:
                ended[int(g)] = (int(r.winner[g]), int(r.turns[g]))
        if len(ended) == N:
            break
    assert len(ended) == N
    return snaps, rec, ended


def test_copy_with_the_same_actions_is_the_original_game():
    snaps, rec, ended = _original()
    for g, (winner, turns) in ended.items():
        game = snaps[g].snapshot()  # the same seed state: the same continuation
        todo = {s: [a for seat, a in rec[g] if seat == s] for s in (0, 1)}
        for _ in range(600):
            if game.ended:
                break
            kinds, masks = game.kinds(), np.asarray(game.masks())
            a = [None, None]
            for s in (0, 1):
                if game.battle(s).kind != cg.KIND_NONE:
                    a[s] = todo[s].pop(0)  # the seat was asked: what it chose in the original
                elif kinds[s] != -1:
                    a[s] = int(np.flatnonzero(masks[s])[0])  # locked into its one option: not asked
            game.step(a[0], a[1])
        assert game.ended and (-1 if game.winner is None else game.winner) == winner and game.turn == turns
        assert not todo[0] and not todo[1]  # every action of the original was used


def test_restored_copies_with_one_seed_are_one_game():
    snaps, _, ended = _original()
    gs = list(ended)
    env = cg.BatchEnv(cg.TEAMS, 2 * len(gs), seed=1, replace_before_rows=True)
    for i, g in enumerate(gs):
        env.restore(2 * i, snaps[g], 555 + i)
        env.restore(2 * i + 1, snaps[g], 555 + i)
    out: dict = {}
    for step in range(600):
        m = np.asarray(env.masks())
        acts = [int(np.flatnonzero(m[k])[(step * 7) % int(m[k].sum())]) for k in range(len(m))]
        t = env.observe_tensors(oracle=True)
        for i in range(len(gs)):
            if 2 * i not in out:
                assert (t.rows[2 * i] == t.rows[2 * i + 1]).all() and (t.mask[2 * i] == t.mask[2 * i + 1]).all()
        env.act(acts)
        r = env.results()
        for k in np.flatnonzero(np.asarray(r.done)):
            out.setdefault(int(k), (int(r.winner[k]), int(r.turns[k])))
        if len(out) == 2 * len(gs):
            break
    assert all(out[2 * i] == out[2 * i + 1] for i in range(len(gs)))

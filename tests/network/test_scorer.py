"""The lookahead scorer (pcsa.network.scorer): on real simulator games its values and odds equal pcsa-modeling's
network stepped through the same decisions, past the 16-decision window too; its history rules one by one; the
returned arrays; batches as dicts and as objects; info and scale.

Uses the committed checkpoint assets/models/phase-b-w16-iter-00100.pt; torch, Champions Gym and the checkpoint are
required (a missing one fails, nothing is skipped).
"""

from __future__ import annotations

import copy
import json
import os
from collections.abc import Sequence
from types import SimpleNamespace

import champions_gym as cg
import numpy as np
import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

from pcsa.common.paths import repo_root  # noqa: E402
from pcsa.network.scorer import Scorer, contract, model  # noqa: E402
from pcsa.network.scorer import checkpoint as ckpt  # noqa: E402
from pcsa.network.scorer.contract import INPUTS, OBS  # noqa: E402
from pcsa.network.scorer.scorer import soft_clip  # noqa: E402

CHECKPOINT = repo_root() / "assets" / "models" / "phase-b-w16-iter-00100.pt"
TOL = 1e-4
# CG 0.9.0.dev11's shipped pool, pinned: each release's pool changes the games a seed draws (dev13 repaired 42 sets
# and the first game fell from 20+ requests to 10), and these tests need long games, not the newest pool
POOL = repo_root() / "tests" / "fixtures" / "cg_pool" / "teams-0.9.0.dev11.json"
WORLDS = ("c012-d0-r0", "c345-d0-r0", "c135-d1-r2")


@pytest.fixture(scope="module")
def net() -> model.Net:
    assert CHECKPOINT.is_file(), f"no committed checkpoint at {CHECKPOINT}"
    return ckpt.load(CHECKPOINT)[0].eval()


def make_scorer(net: model.Net, **kw) -> Scorer:
    return Scorer(net=net, threads=2, **kw)


def store_scorer(net: model.Net) -> Scorer:
    """A scorer keeping its own store of roots (history 0), as when Champions Gym sends no history."""
    return make_scorer(net, history=0)


@pytest.fixture(scope="module")
def games() -> list[list[dict]]:
    """Seat 0's requests of six tower games in the live order, the opponent's rows filled with their true builds
    (oracle), longest first."""
    n = 6
    env = cg.BatchEnv(str(POOL), n, seed=7, replace_before_rows=True)
    seqs: list[list[dict]] = [[] for _ in range(n)]
    done: set = set()
    for _ in range(600):
        t = env.observe_tensors(oracle=True)
        seat = np.asarray(t.seat)
        for g in range(n):
            if g not in done and seat[g] == 0:
                seqs[g].append({k: np.asarray(getattr(t, k))[g].copy() for k in OBS})
        env.act(env.builtin_actions("tower"))
        done |= set(np.flatnonzero(np.asarray(env.results().done)).tolist())
        if len(done) == n:
            break
    return sorted(seqs, key=len, reverse=True)


def batch(key: int, turn: int, worlds: list[str], roots: list[dict], leaves: Sequence[tuple[int, dict]] = (),
          history: list[list[dict]] | None = None) -> dict:  # fmt: skip
    """A scorer batch as plain dicts: per world its history entries (`history`, oldest first) and its
    root, then the leaves (world index, observation). Without `history` the positions have no history field."""
    rows, world, kind = [], [], []  # kind: 0 leaf, 1 root, 2 history entry
    for w, root in enumerate(roots):
        for obs in (history or [[] for _ in roots])[w]:
            rows, world, kind = rows + [obs], world + [w], kind + [2]
        rows, world, kind = rows + [root], world + [w], kind + [1]
    for w, obs in leaves:
        rows, world, kind = rows + [obs], world + [w], kind + [0]
    world_a, kind_a = np.asarray(world), np.asarray(kind)
    at_root = {w: i for i, (w, k) in enumerate(zip(world, kind, strict=True)) if k == 1}
    positions = {"world": world_a, "root": kind_a == 1, "root_index": np.asarray([at_root[w] for w in world])}
    if history is not None:
        positions["history"] = kind_a == 2
    return {"battle_key": key, "turn": turn, "worlds": list(worlds), "positions": positions,
            "obs": {k: np.stack([r[k] for r in rows]) for k in OBS}}  # fmt: skip


def rows_of(b: dict) -> tuple[np.ndarray, np.ndarray]:
    """(the roots' rows in world order, the leaves' rows in the order given)."""
    p = b["positions"]
    leaves = ~p["root"] & ~p.get("history", np.zeros_like(p["root"]))
    return np.flatnonzero(p["root"]), np.flatnonzero(leaves)


def as_objects(b: dict) -> SimpleNamespace:
    """The same batch with attributes, as SCORER.md 0.2's ScorerBatch: the arrays in a champions_gym Tensors, the
    positions int32 on the batch."""
    n = len(b["obs"]["mask"])
    t = cg.new_tensors(n)
    for k in (*INPUTS, "kind"):
        getattr(t, k)[...] = b["obs"][k]
        getattr(t, k).setflags(write=False)  # the binding's arrays are read-only views
    positions = {k: np.asarray(v, np.int32) for k, v in b["positions"].items()}
    return SimpleNamespace(battle_key=b["battle_key"], turn=b["turn"], worlds=b["worlds"], n=n, obs=t, **positions)


def reference(net: model.Net, game: list[dict]) -> tuple[dict, dict]:
    """pcsa-modeling's network over one game: stepped from a Cache, and in one pass over the whole game."""
    cache = model.Cache(net, 1)
    stepped: dict = {"value": [], "odds": []}
    with torch.no_grad():
        for obs in game:
            out = net(
                model.inputs({k: obs[k][None] for k in INPUTS}), memory=cache, slots=torch.zeros(1, dtype=torch.long)
            )
            stepped["value"].append(float(out["value"][0]))
            stepped["odds"].append(out["opp_scores"][0].exp().numpy())
        whole = net(
            model.inputs({k: np.stack([o[k] for o in game]) for k in INPUTS}), seq=torch.arange(len(game))[None]
        )
    return stepped, {"value": whole["value"].numpy(), "odds": whole["opp_scores"].exp().numpy()}


def clip(value: float) -> float:
    """A value put on the scorer's scale, as the scorer does (soft_clip)."""
    return float(soft_clip(np.array([value], dtype=np.float64), -1.0, 1.0)[0])


def test_soft_clip_keeps_the_order_on_the_scale() -> None:
    """Values beyond the scale stay apart and in order (run 20261204-172904-run battle 2 turn 5: every action 1.0)."""
    raw = np.array([-3.0, -1.2, -0.95, -0.5, 0.0, 0.5, 0.89, 0.95, 1.0, 1.2, 3.0], dtype=np.float64)
    out = soft_clip(raw, -1.0, 1.0).astype(np.float32)
    assert np.all(np.diff(out) > 0) and out.min() > -1.0 and out.max() < 1.0
    assert np.allclose(out[[3, 4, 5, 6]], raw[[3, 4, 5, 6]])  # inside the outer tenth: unchanged


def window_value(net: model.Net, seq: list[dict]) -> float:
    """The value of the last of these decisions after a fresh pass over all of them."""
    with torch.no_grad():
        out = net(model.inputs({k: np.stack([o[k] for o in seq]) for k in INPUTS}), seq=torch.arange(len(seq))[None])
    return float(out["value"][-1])


@pytest.mark.parametrize("sent", [False, True], ids=["own-store", "history-sent"])
def test_parity_with_the_network_stepped_through_the_games(net, games, sent):
    """Root k: the network's value and odds at decision k; leaf k + 1: its value at decision k + 1; for every k,
    including the decisions past the window, and for a request asked again. With the scorer's own store of roots
    and with the history sent in the batch."""
    play = games[:3]
    assert len(play[0]) > 20 and all(len(g) > 2 for g in play)
    refs = [reference(net, g) for g in play]
    for stepped, whole in refs:  # the two ways of running pcsa-modeling's network agree
        assert np.allclose(stepped["value"], whole["value"], atol=TOL)
        assert np.allclose(np.stack(stepped["odds"]), whole["odds"], atol=TOL)
    inside = np.concatenate([np.abs(stepped["value"]) < 1 for stepped, _ in refs])
    assert inside.mean() > 0.9  # few values are clamped, so the comparison below sees the network's own
    other = [obs for g in games[3:] for obs in g]
    scorer = make_scorer(net, history=15 if sent else 0)
    checked = 0
    for k in range(len(play[0]) - 1):
        live = [w for w, g in enumerate(play) if len(g) > k + 1]
        leaves = [(i, play[w][k + 1]) for i, w in enumerate(live)]
        leaves += [(0, other[(3 * k + j) % len(other)]) for j in range(3)]  # unrelated positions in the first world
        history = [play[w][max(0, k - 15) : k] for w in live] if sent else None
        b = batch(1, k, [WORLDS[w] for w in live], [play[w][k] for w in live], leaves, history)
        roots, leaf_rows = rows_of(b)
        for again in (False, True) if k == 17 else (False,):  # decision 17 is asked twice: the same request again
            values, odds, _ = scorer.score(b)
            kept = min(k, 15) if sent or again else min(k, 16)
            assert scorer.last["history"] == {WORLDS[w]: kept for w in live}
            for i, w in enumerate(live):
                stepped, whole = refs[w]
                root, leaf = roots[i], leaf_rows[i]
                assert abs(values[root] - clip(stepped["value"][k])) < TOL
                assert abs(values[root] - clip(whole["value"][k])) < TOL
                assert np.abs(odds[root] - stepped["odds"][k]).max() < TOL
                assert abs(values[leaf] - clip(stepped["value"][k + 1])) < TOL
                assert not odds[leaf].any()
            game = play[live[0]]
            for j in range(3):  # an unrelated leaf: after the first world's last 14 earlier roots and its root
                seq = game[max(0, k - 14) : k + 1] + [other[(3 * k + j) % len(other)]]
                assert abs(values[leaf_rows[len(live) + j]] - clip(window_value(net, seq))) < TOL
            if sent:
                entries = b["positions"]["history"]
                assert not values[entries].any() and not odds[entries].any()
            checked += 1
    assert checked >= 21
    assert bool(scorer.memory.store) != sent  # the store is used only when the history is not sent


def test_observe_adds_the_roots_as_a_call_would(net, games):
    game = games[0]
    scored, observed = store_scorer(net), store_scorer(net)
    for k in range(18):
        b = batch(2, k, [WORLDS[0]], [game[k]], [(0, game[k + 1])])
        scored.score(b)
        observed.observe({**b, "obs": {key: v[:1] for key, v in b["obs"].items()},
                          "positions": {name: v[:1] for name, v in b["positions"].items()}})  # fmt: skip
    b = batch(2, 18, [WORLDS[0]], [game[18]], [(0, game[19])])
    assert observed.last["call"] == "observed" and observed.counts["observed"] == 18
    assert np.allclose(scored.score(b)[0], observed.score(b)[0], atol=1e-6)


# History rules ---------------------------------------------------------------------------------------------------


def _tracks(scorer: Scorer, key: int) -> dict:
    return scorer.memory.store[key]


def test_a_redraw_keeps_the_history(net, games):
    g = games[0]
    s = store_scorer(net)
    for k, world in enumerate(["c013-d0-r0", "c013-d0-r1", "c013-d0-r1", "c013-d0-r3"]):
        s.score(batch(1, k, [world], [g[k]], [(0, g[k + 1])]))
        assert s.last["history"] == {world: k}
    assert list(_tracks(s, 1)) == ["c013-d0"]


def test_a_new_draw_starts_from_its_threes_d0(net, games):
    g, h = games[0], games[1]
    s = store_scorer(net)
    for k in range(3):
        s.score(batch(1, k, ["c013-d0-r0", "c245-d0-r0"], [g[k], h[k]]))
    s.score(batch(1, 3, ["c013-d0-r0", "c013-d1-r0"], [g[3], h[3]]))
    assert s.last["history"] == {"c013-d0-r0": 3, "c013-d1-r0": 3}
    d0, d1 = _tracks(s, 1)["c013-d0"].tokens, _tracks(s, 1)["c013-d1"].tokens
    assert len(d1) == 4 and all(torch.equal(a, b) for a, b in zip(d0[:3], d1[:3], strict=True))
    assert s.memory.counts["started_from_d0"] == 1


def test_a_new_three_starts_from_the_world_sharing_the_most_preview_indices(net, games):
    g, h, j = games[0], games[1], games[2]
    s = store_scorer(net)
    s.score(batch(1, 0, ["c015-d0-r0", "c023-d0-r0", "c345-d0-r0"], [g[0], h[0], j[0]]))
    s.score(batch(1, 1, ["c015-d0-r0", "c023-d0-r0", "c345-d0-r0"], [g[1], h[1], j[1]]))
    before = {sid: list(t.tokens) for sid, t in _tracks(s, 1).items()}
    s.score(batch(1, 2, ["c014-d0-r0", "c012-d0-r0", "c234-d0-r0", "odd-id"], [g[2], g[2], h[2], h[2]]))
    assert s.last["history"] == {"c014-d0-r0": 2, "c012-d0-r0": 2, "c234-d0-r0": 2, "odd-id": 0}
    after = _tracks(s, 1)
    same = lambda a, b: all(torch.equal(x, y) for x, y in zip(a, b, strict=True))  # noqa: E731
    assert same(after["c014-d0"].tokens[:2], before["c015-d0"])  # shares 0, 1 with c015 (only 1 with c023)
    assert same(after["c012-d0"].tokens[:2], before["c015-d0"])  # a tie with c023: the first kept
    assert same(after["c234-d0"].tokens[:2], before["c023-d0"])  # shares 2, 3 with c023, 3, 4 with c345: the first
    assert len(after["odd-id"].tokens) == 1  # not a c<three>-d<draw> id: its own, empty


def test_ids_missing_from_a_call_are_dropped(net, games):
    g = games[0]
    s = store_scorer(net)
    s.score(batch(1, 0, ["c012-d0-r0", "c345-d0-r0"], [g[0], g[0]]))
    s.score(batch(1, 1, ["c012-d0-r0"], [g[1]]))
    assert list(_tracks(s, 1)) == ["c012-d0"]
    s.score(batch(1, 2, ["c012-d0-r0", "c345-d0-r0"], [g[2], g[2]]))
    assert s.last["history"] == {"c012-d0-r0": 2, "c345-d0-r0": 0}  # back as a new id: nothing shared, empty


def test_the_same_request_asked_again_replaces_the_newest_root(net, games):
    g = games[0]
    s = store_scorer(net)
    for k in range(3):
        s.score(batch(1, k, [WORLDS[0]], [g[k]], [(0, g[k + 1])]))
    first = s.score(batch(1, 3, [WORLDS[0]], [g[3]], [(0, g[4])]))
    again = s.score(batch(1, 3, [WORLDS[0]], [g[3]], [(0, g[4])]))
    assert s.last["history"] == {WORLDS[0]: 3} and len(_tracks(s, 1)["c012-d0"].tokens) == 4
    assert np.array_equal(first[0], again[0]) and s.memory.counts["asked_again"] == 1
    s.score(batch(1, 4, [WORLDS[0]], [g[3]], [(0, g[4])]))  # the same arrays at another turn: a new request
    assert s.last["history"] == {WORLDS[0]: 4}
    s.score(batch(1, 4, [WORLDS[0]], [g[5]], [(0, g[6])]))  # the same turn, other arrays: a new request
    assert s.last["history"] == {WORLDS[0]: 5}


def test_battles_past_the_limit_drop_the_least_recently_used(net, games):
    g = games[0]
    s = store_scorer(net)
    s.memory.battles = 4
    for key in (1, 2, 3, 4, 1, 5):
        s.score(batch(key, 0, [WORLDS[0]], [g[0]]))
    assert list(s.memory.store) == [3, 4, 1, 5]
    s.score(batch(2, 1, [WORLDS[0]], [g[1]]))
    assert s.last["history"] == {WORLDS[0]: 0}
    assert s.memory.counts["battles_dropped"] == 2


def test_interleaved_battles_keep_their_histories(net, games):
    """play_games interleaves many games through one player: 30 battles at once keep every history."""
    g = games[0]
    s = store_scorer(net)
    for k in range(3):
        for key in range(30):
            s.score(batch(key, k, [WORLDS[0]], [g[k]]))
            assert s.last["history"] == {WORLDS[0]: k}
    assert len(s.memory.store) == 30 and s.memory.counts["battles_dropped"] == 0


def test_the_history_is_asked_of_champions_gym_by_default(net, games):
    """By default the scorer asks for the network's window less one and reads the batch's history entries; its own
    store stays empty."""
    g = games[0]
    s = make_scorer(net)
    assert s.history == s.window - 1 == 15
    assert make_scorer(net, history=0).history == 0
    sent = s.score(batch(1, 3, [WORLDS[0]], [g[3]], [(0, g[4])], history=[g[:3]]))
    assert s.last["history"] == {WORLDS[0]: 3} and not s.memory.store
    assert abs(sent[0][4] - clip(window_value(net, g[:5]))) < TOL


# The arrays returned ---------------------------------------------------------------------------------------------


def test_values_clamped_not_finite_kept_odds_at_roots_only(net, games):
    g = games[0]
    b = batch(1, 0, list(WORLDS[:2]), [g[0], g[1]], [(0, g[1]), (1, g[2]), (1, g[3])])
    values, odds, _ = make_scorer(net).score(b)
    assert values.shape == (5,) and odds.shape == (5, 14) and values.dtype == odds.dtype == np.float32
    assert np.allclose(odds[:2].sum(1), 1.0, atol=1e-5) and not odds[2:].any()
    assert ((odds[:2] > 0) <= (b["obs"]["opp_prior"][:2] > 0)).all()
    assert np.isfinite(values).all() and (np.abs(values) <= 1).all()
    big = copy.deepcopy(net)
    with torch.no_grad():
        big.value[-1].bias.fill_(50.0)
    high = make_scorer(big).score(b)[0]
    assert ((high > 0.99) & (high < 1.0)).all()  # squeezed onto the scale, not clipped to one value
    with torch.no_grad():
        big.value[-1].bias.fill_(float("nan"))
    values, odds, _ = make_scorer(big).score(b)
    assert np.isnan(values).all() and np.allclose(odds[:2].sum(1), 1.0, atol=1e-5)


def test_leaves_outside_the_training_windows_are_counted(net, games):
    """Leaves reached through replacements played on (`after` above 0) and leaves where we have no choice (kind 3)
    are scored as any leaf and counted in `last` and `counts`."""
    g = games[0]
    b = batch(1, 0, [WORLDS[0]], [g[0]], [(0, g[1]), (0, g[2]), (0, g[3]), (0, g[4])])
    b["positions"]["after"] = np.asarray([0, 0, 1, 2, 0])
    b["obs"]["kind"] = np.asarray([1, 1, 1, 3, 3], np.int32)
    s = make_scorer(net)
    for x in (b, as_objects(b)):
        s.score(x)
        assert (s.last["leaves"], s.last["leaves_after"], s.last["leaves_no_choice"]) == (4, 2, 2)
    assert s.counts["leaves_after"] == 4 and s.counts["leaves_no_choice"] == 4
    s.score(batch(1, 1, [WORLDS[0]], [g[1]], [(0, g[2])]))  # no `after` field: none played on
    assert s.last["leaves_after"] == 0


def test_between_positions_are_not_read(net, games):
    """Our replace requests inside a line (`between`) get 0 and no odds and are not counted as leaves; named by no
    leaf's `prev` (here there is no `prev` at all), they leave the other positions' answers as they are without
    them."""
    g = games[0]
    b = batch(1, 0, [WORLDS[0]], [g[0]], [(0, g[1]), (0, g[2]), (0, g[3])])
    b["positions"]["between"] = np.asarray([0, 0, 1, 0])
    s = make_scorer(net)
    values, odds, notes = s.score(b)
    assert values[2] == 0 and not odds[2].any() and notes["leaves"] == 2
    plain = make_scorer(net).score(batch(1, 0, [WORLDS[0]], [g[0]], [(0, g[1]), (0, g[3])]))
    assert np.allclose(values[[0, 1, 3]], plain[0], atol=1e-6) and np.allclose(odds[[0, 1, 3]], plain[1], atol=1e-6)
    b["positions"]["between"] = np.asarray([1, 0, 0, 0])
    with pytest.raises(ValueError, match="of one kind"):
        s.score(b)


def lines_batch(worlds: list[str], roots: list[dict], history: list[list[dict]],
                lines: Sequence[tuple[int, dict, bool, int]]) -> tuple[dict, list[list[dict] | None]]:  # fmt: skip
    """A batch with between positions: per world its history entries and root, then `lines` in order, each (world,
    observation, a between position or a leaf, prev: an index into `lines` or -1). -> (the batch, per position the
    window a leaf reads, the last 16 of its world's history, its root, its between positions in order and itself;
    None for the other positions)."""
    b = batch(1, 9, worlds, roots, [(w, obs) for w, obs, _, _ in lines], history)
    first = len(b["obs"]["mask"]) - len(lines)
    p = b["positions"]
    p["between"] = np.concatenate([np.zeros(first, bool), [between for _, _, between, _ in lines]])
    p["prev"] = np.asarray([-1] * first + [first + j if j >= 0 else -1 for _, _, _, j in lines])
    b["obs"]["kind"] = np.asarray([1] * first + [2 if between else 1 for _, _, between, _ in lines], np.int32)
    windows: list[list[dict] | None] = [None] * first
    for w, obs, between, j in lines:
        chain = []
        while j >= 0:
            chain.insert(0, lines[j][1])
            j = lines[j][3]
        windows.append(None if between else (history[w] + [roots[w]] + chain + [obs])[-16:])
    return b, windows


def line_items(w: int, pool: list[dict], at: int) -> list[tuple[int, dict, bool, int]]:
    """World w's lines, `at` their first index in the call's list: leaves with no between, after a between shared by
    three leaves, and after that between and a second one."""
    o = lambda k: pool[(7 * at + k) % len(pool)]  # noqa: E731
    return [(w, o(0), True, -1), (w, o(1), False, -1), (w, o(2), False, at), (w, o(3), False, at),
            (w, o(4), True, at), (w, o(5), False, at), (w, o(6), False, at + 4), (w, o(7), False, at + 4),
            (w, o(8), False, -1)]  # fmt: skip


def test_a_leafs_window_holds_its_between_positions(net, games):
    """A leaf after between positions (0, 1 or 2 of them, one shared by three leaves) reads the last 16 of: its world's
    history, the root, its between positions in order, the leaf; with a short history (3), one where the second
    between pushes the window past 16 (13) and a full one (15, every between pushes an older entry out). Equal to a
    fresh pass over that window, for batches as dicts and as objects; between positions get 0 and no odds."""
    g, pool = games[0], [obs for game in games[3:] for obs in game]
    history = [g[0:3], g[2:15], g[4:19]]
    roots = [g[3], g[15], g[19]]
    lines = [item for w in range(3) for item in line_items(w, pool, 9 * w)]
    b, windows = lines_batch(list(WORLDS), roots, history, lines)
    s = make_scorer(net)
    between = b["positions"]["between"]
    for x in (b, as_objects(b)):
        values, odds, notes = s.score(x)
        assert notes["between"] == int(between.sum()) == 6 and notes["leaves"] == 21
        assert s.last["history"] == {WORLDS[0]: 3, WORLDS[1]: 13, WORLDS[2]: 15}
        assert not values[between].any() and not odds[between].any()
        for row, window in enumerate(windows):
            if window is not None:
                assert abs(values[row] - clip(window_value(net, window))) < TOL
                assert not odds[row].any()
    plain = dict(b, positions={k: v for k, v in b["positions"].items() if k != "prev"})
    moved = s.score(plain)[0] - values  # without `prev` the windows leave the between positions out
    leaves_after = [row for row, w in enumerate(windows) if w is not None and b["positions"]["prev"][row] >= 0]
    assert np.abs(moved[leaves_after]).max() > 1e-3


def test_leaves_with_between_positions_in_small_chunks(net, games):
    g, pool = games[0], [obs for game in games[3:] for obs in game]
    lines = [item for w in range(2) for item in line_items(w, pool, 9 * w)]
    b, _ = lines_batch(list(WORLDS[:2]), [g[3], g[19]], [g[0:3], g[4:19]], lines)
    small = make_scorer(net)
    small.chunk = 2
    assert np.allclose(small.score(b)[0], make_scorer(net).score(b)[0], atol=1e-6)


def test_a_prev_that_names_no_earlier_between_is_refused(net, games):
    g = games[0]
    b, _ = lines_batch([WORLDS[0]], [g[0]], [[]], [(0, g[1], True, -1), (0, g[2], False, 0)])
    make_scorer(net).score(b)
    # a leaf naming itself, a leaf naming a leaf, a between naming the root, a prev below -1
    cases = (([-1, -1, 2], [0, 1, 0]), ([-1, -1, 1], [0, 0, 0]), ([-1, 0, 1], [0, 1, 0]), ([-1, -1, -7], [0, 1, 0]))
    for prev, between in cases:
        bad = dict(b, positions={**b["positions"], "prev": np.asarray(prev), "between": np.asarray(between)})
        with pytest.raises(ValueError, match="prev"):
            make_scorer(net).score(bad)


def test_the_notes_are_a_small_plain_dict(net, games):
    """The third answer, which Champions Gym puts under notes.search.scorer.notes: counts, the shortest and longest
    history of the call's worlds, and two times rounded to 2 decimals; plain ints and floats."""
    g, h = games[0], games[1]
    b = batch(1, 2, list(WORLDS[:2]), [g[2], h[2]], [(0, g[3]), (0, g[4]), (1, h[3])], history=[[g[0], g[1]], []])
    b["positions"]["after"] = np.asarray([0, 0, 0, 0, 0, 1, 0])  # two entries, two roots, three leaves
    b["obs"]["kind"] = np.asarray([1, 1, 1, 1, 1, 1, 3], np.int32)
    notes = make_scorer(net).score(b)[2]
    assert set(notes) == {"leaves", "after", "no_choice", "between", "history", "embed_ms", "net_ms"}
    assert (notes["leaves"], notes["after"], notes["no_choice"], notes["between"], notes["history"]) == (
        3,
        1,
        1,
        0,
        [0, 2],
    )
    assert json.loads(json.dumps(notes)) == notes
    assert all(type(notes[k]) is int for k in ("leaves", "after", "no_choice", "between"))
    assert type(notes["history"][0]) is int
    for k in ("embed_ms", "net_ms"):
        assert type(notes[k]) is float and notes[k] >= 0 and round(notes[k], 2) == notes[k]
    empty = make_scorer(net).score(dict(b, worlds=[], positions={k: v[:0] for k, v in b["positions"].items()},
                                        obs={k: v[:0] for k, v in b["obs"].items()}))  # fmt: skip
    assert empty[0].shape == (0,) and empty[2] == {"leaves": 0, "after": 0, "no_choice": 0, "between": 0,
                                                   "history": [0, 0], "embed_ms": 0.0, "net_ms": 0.0}  # fmt: skip


def test_odds_are_uniform_when_the_prior_is_all_zero(net, games):
    root = dict(games[0][0], opp_prior=np.zeros(14, np.float32))
    _, odds, _ = make_scorer(net).score(batch(1, 0, [WORLDS[0]], [root]))
    assert np.allclose(odds[0], 1 / 14, atol=1e-6)


def test_batches_as_dicts_and_as_objects_give_the_same_answer(net, games):
    g = games[0]
    b = batch(1, 0, list(WORLDS[:2]), [g[0], g[1]], [(0, g[1]), (1, g[2])])
    records = dict(b, positions=[{"world": w, "root": r, "root_index": i}
                                 for w, r, i in zip(*b["positions"].values(), strict=True)])  # fmt: skip
    answers = [make_scorer(net).score(x) for x in (b, as_objects(b), records)]
    for values, odds, _ in answers[1:]:
        assert np.array_equal(values, answers[0][0]) and np.array_equal(odds, answers[0][1])


def test_a_sent_history_as_dicts_and_as_objects(net, games):
    g, h = games[0], games[1]
    b = batch(1, 2, list(WORLDS[:2]), [g[2], h[2]], [(0, g[3]), (1, h[3])], history=[[g[0], g[1]], [h[1]]])
    scorer = make_scorer(net, history=15)
    first = scorer.score(b)
    assert scorer.last["history"] == {WORLDS[0]: 2, WORLDS[1]: 1} and scorer.last["history_entries"] == 3
    second = scorer.score(as_objects(b))
    assert np.array_equal(first[0], second[0]) and np.array_equal(first[1], second[1])
    scorer.observe(b)  # the history is sent: nothing kept
    assert not scorer.memory.store and scorer.counts["observed"] == 0


def test_a_malformed_batch_is_refused(net, games):
    g = games[0]
    b = batch(1, 0, list(WORLDS[:2]), [g[0], g[1]])
    s = store_scorer(net)
    with pytest.raises(ValueError, match="exactly one root"):
        s.score(dict(b, worlds=list(WORLDS)))
    with pytest.raises(ValueError, match="no rows"):
        s.score(dict(b, obs={k: v for k, v in b["obs"].items() if k != "rows"}))


def test_leaves_in_small_chunks_give_the_same_values(net, games):
    g = games[0]
    b = batch(1, 0, [WORLDS[0]], [g[0]], [(0, obs) for obs in g[1:12]])
    small = make_scorer(net)
    small.chunk = 3
    assert np.allclose(small.score(b)[0], make_scorer(net).score(b)[0], atol=1e-6)


def test_info_and_scale(net):
    s = Scorer(str(CHECKPOINT))
    assert s.scale == (-1.0, 1.0)
    assert s.info["contract"] == contract.cg_contract()["contract"] == "0.7"
    assert s.info["layout_hash"] == contract.layout().hash and s.info["window"] == 16
    assert s.info["shapes"]["rows"] == [6, 312] and set(s.info["vocab"]) >= {"species", "moves"}
    assert s.info["model_hash"] == ckpt.file_hash(CHECKPOINT) and s.info["model_id"] == os.path.abspath(CHECKPOINT)
    assert sum(p.numel() for p in s.net.parameters()) == 723_727

"""The collector: games in a BatchEnv, written as whole sequences (data.py), with game copies.

Decisions are observed with the opponent's true builds. With a learner, it holds one seat of every game. At chosen
turns the game is copied and each legal pair of actions is played to the end by a finisher, giving the turn's cells.
Chosen decisions can also get a sequence filled with the heuristic build as it stood then (labels on the last row)."""

from __future__ import annotations

import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

import champions_gym as cg
from pcsa.network.scorer import contract, model
from trainer import builds, data
from pcsa.network.scorer.contract import ACTIONS, INPUTS, KIND_TURN, MOVE_SLOTS, OPP_ACTIVE, OWN_ROWS, ROWS, SWITCH0

MODEL = "model"
CLONE = "clone"  # a network whose turn actions are its own guess of the opponent's action, read in the other seat's view
MATCH = "match"  # a finisher: each seat of the copy played by whoever held it in the game
IDLE, NEED_A, NEED_B, RUN = 0, 1, 2, 3
LABEL_DTYPES = {"own_action": np.int8, "opp_action": np.int8, "opp_forced": np.uint8, "opp_move": np.int32, "opp_shown": np.uint8}
TRUE_SHAPES = {"opp_true_slot": ((3,), np.int8), "opp_true_moves": ((3, 4), np.int32), "opp_true_item": ((3,), np.int32),
               "opp_true_ability": ((3,), np.int32), "opp_true_nature": ((3,), np.uint8), "opp_true_points": ((3, 6), np.uint8)}  # fmt: skip


# the Battle Tower AI only: a lookahead mix collects too slowly
TOWER_PLAYERS = (("tower", 1.0),)


@dataclass(frozen=True)
class CollectConfig:
    games: int = 1000  # games to record
    envs: int = 256  # games played at once; each slot records an equal share, so short games are not over-counted
    seed: int = 0
    threads: int = 8
    players: tuple = TOWER_PLAYERS  # (name, weight): drawn per seat per game; "model" is the network
    learner: str = ""  # a player's name: it has one seat of every game (a random one), the players are its opponents;
    # heuristic-build sequences are then made for its seats only
    live_order: bool = True  # a replace decision before its turn's rows, as on the phone
    max_steps: int = 1000
    branch_per_game: float = 1.0  # turns copied per game, on average; each gives both seats' rows their cells
    finishers: tuple = (("tower", 1.0),)  # who plays a copy to the end, drawn per copied turn; "model" and "match" allowed
    copy_slots: int = 1024  # copies played at once
    copy_batch: int = 64  # copied turns gathered before their copies are played together
    heuristic_per_seat: float = 0.0  # heuristic-build sequences per seat per game, on average
    shard_games: int = 1000
    teams: str | None = None  # a teams file; None: CG's shipped pool
    team_weights: tuple | None = None  # one per team of `teams`, for both seats; None: uniform draws
    agent_weights: tuple | None = None  # one per team of `teams`: the learner's seat draws from these and is seat 0 of
    # every game; `team_weights` are then the other seat's (both must be given)
    picker: tuple | str | None = None  # who answers team preview (the gym's `picker`): one for both seats, or
    # (seat 0's, seat 1's); None: random picks
    clone: str = ""  # a player's name (a network in `nets`): at a turn its action is drawn from that network's odds of
    # the opponent's action in the other seat's view (what the live tune of the opponent head fits); its replacements
    # are the network's own
    clone_sharpen: float = 1.0  # the clone's odds are raised to this power before the draw (above 1: fewer unlikely moves)
    balanced_seats: bool = False  # with agent_weights: the learner is seat g % 2 of game slot g instead of seat 0


def _team_weights(cfg: CollectConfig) -> list[float] | tuple[list[float], list[float]] | None:
    """`cfg.team_weights` as the gym's BatchEnv takes them: one sequence for both seats, or with `agent_weights` the
    pair (the learner's seat's, the other seat's)."""
    if cfg.agent_weights is not None:
        if cfg.team_weights is None:
            raise ValueError("agent_weights need team_weights for the other seat")
        return [float(w) for w in cfg.agent_weights], [float(w) for w in cfg.team_weights]
    return None if cfg.team_weights is None else [float(w) for w in cfg.team_weights]


def _env_args(cfg: CollectConfig, n: int) -> dict:
    """The gym's arguments for the teams' draws and picks, for `n` games."""
    out: dict = {"team_weights": _team_weights(cfg)}
    if cfg.agent_weights is not None:
        out["agent_seat"] = [g % 2 for g in range(n)] if cfg.balanced_seats else 0
    if cfg.picker:
        out["picker"] = tuple(cfg.picker) if isinstance(cfg.picker, (tuple, list)) else cfg.picker
    return out


def _weights(pairs: tuple) -> tuple[list[str], np.ndarray]:
    names = [str(p) for p, _ in pairs]
    w = np.asarray([float(x) for _, x in pairs])
    return names, w / w.sum()


def own_to_view(own_rows: np.ndarray, own_ids: np.ndarray, view_ids: np.ndarray, lay: contract.Layout) -> np.ndarray:
    """[14]: a player's own action -> its number in the other player's view of it (opp_prior's numbering), -1
    when it cannot be found. Moves are matched by id among the slots of row 3 there, switches by species."""
    perm = np.full(ACTIONS, -1, np.int64)
    active = int(own_rows[:OWN_ROWS, lay.is_active].argmax())
    mine, theirs = own_ids[active, list(lay.id_moves)], view_ids[OPP_ACTIVE, list(lay.id_moves)]
    for i in range(MOVE_SLOTS):
        at = np.flatnonzero(theirs == mine[i]) if mine[i] else ()
        if len(at) == 1:
            perm[i], perm[MOVE_SLOTS + i] = at[0], MOVE_SLOTS + at[0]
    for p in range(OWN_ROWS):
        sp = own_ids[p, lay.id_species]
        at = np.flatnonzero(view_ids[OWN_ROWS:ROWS, lay.id_species] == sp) if sp else ()
        if len(at) == 1:
            perm[SWITCH0 + p] = SWITCH0 + at[0]
    return perm


class Store:
    """The rows of the games in play: [N, 2, T, ...] by game slot, seat and the seat's decision count."""

    def __init__(self, n: int, t: int = 64) -> None:
        self.n, self.t = n, t
        self.a: dict[str, np.ndarray] = {}
        for k in data.OBS_KEYS:
            self.a[k] = np.zeros((n, 2, t, *cg.SHAPES[k]), cg.DTYPES[k])
        for k, dt in LABEL_DTYPES.items():
            self.a[k] = np.zeros((n, 2, t), dt)
        for k, (shape, dt) in TRUE_SHAPES.items():
            self.a[k] = np.zeros((n, 2, t, *shape), dt)
        for k, dt in data.ROW_EXTRA.items():
            self.a[k] = np.zeros((n, 2, t), dt)
        self.a["refused"] = np.zeros((n, 2, t), np.bool_)
        self.count = np.zeros((n, 2), np.int64)
        self.cf: dict[tuple[int, int], list] = {}

    def add(self, obs, seat: np.ndarray, actor: np.ndarray, logp: np.ndarray, value: np.ndarray) -> np.ndarray:
        """One row per game slot (its pending seat's decision). -> each row's place in its seat's sequence."""
        ar = np.arange(self.n)
        pos = self.count[ar, seat]
        if pos.max() >= self.t:
            for k, v in self.a.items():
                self.a[k] = np.concatenate([v, np.zeros_like(v)], axis=2)
            self.t *= 2
        for k in data.OBS_KEYS:
            self.a[k][ar, seat, pos] = np.asarray(getattr(obs, k))
        self.a["actor"][ar, seat, pos], self.a["logp"][ar, seat, pos], self.a["value_pred"][ar, seat, pos] = actor, logp, value
        for k in ("labelled", "refused"):
            self.a[k][ar, seat, pos] = False
        self.count[ar, seat] = pos + 1
        return pos

    def label(self, lab, stats: Counter) -> None:
        """The labels of the decisions the last act completed, matched to their rows by decision number."""
        gs, ss = np.nonzero(np.asarray(lab.valid))
        if not len(gs):
            return
        d, c = np.asarray(lab.decision)[gs, ss], self.count[gs, ss]
        pos = np.full(len(gs), -1, np.int64)
        for back in range(1, 6):
            p = c - back
            hit = (p >= 0) & (pos < 0)
            hit &= self.a["decision"][gs, ss, np.maximum(p, 0)] == d
            pos[hit] = p[hit]
        found = pos >= 0
        stats["labels"] += len(gs)
        stats["labels_unmatched"] += int((~found).sum())
        gs, ss, pos = gs[found], ss[found], pos[found]
        ref = np.asarray(lab.refused)[gs, ss].astype(bool)
        self.a["refused"][gs, ss, pos] = ref
        stats["refused"] += int(ref.sum())
        gs, ss, pos = gs[~ref], ss[~ref], pos[~ref]
        for k in (*LABEL_DTYPES, *TRUE_SHAPES):
            self.a[k][gs, ss, pos] = np.asarray(getattr(lab, k))[gs, ss]
        self.a["labelled"][gs, ss, pos] = True

    def take(self, g: int, s: int, stats: Counter) -> dict | None:
        """The seat's finished sequence: its labelled rows in order, with the cells of its branched rows."""
        t = int(self.count[g, s])
        keep = self.a["labelled"][g, s, :t]
        stats["rows_unlabelled"] += int((~keep & ~self.a["refused"][g, s, :t]).sum())
        cf = self.cf.pop((g, s), [])
        if not keep.any():
            return None
        seq = {k: self.a[k][g, s, :t][keep].copy() for k in data.ROW_KEYS}
        new = np.cumsum(keep) - 1
        seq["cf"] = [(int(new[p]), cell, f) for (p, cell, f) in cf if keep[p]]  # cell: filled once played out
        return seq

    def history(self, g: int, s: int, upto: int) -> dict:
        """The model's inputs of the seat's first `upto` decisions that were not refused."""
        keep = ~self.a["refused"][g, s, :upto]
        return {k: self.a[k][g, s, :upto][keep] for k in INPUTS}

    def reset(self, g: int) -> None:
        self.count[g] = 0
        self.cf.pop((g, 0), None)
        self.cf.pop((g, 1), None)


class Cloner:
    """The clone's turns. Its network is asked, in the other seat's view of the game (the opponent's true builds
    seen, as the live rows are made), what the opponent will do; the clone's action is drawn from those odds. The
    network's memory of that view is one slot per game and viewing seat: the turn requests the clone answered and
    the viewer's own replace requests."""

    def __init__(self, net: model.Net, n: int, device, lay: contract.Layout, seed: int, sharpen: float = 1.0) -> None:
        self.net, self.device, self.lay, self.sharpen = net, device, lay, float(sharpen)
        self.mem = model.Cache(net, 2 * n, device)
        self.rng = np.random.default_rng(seed)

    def reset(self, g: int) -> None:
        self.mem.reset([2 * g, 2 * g + 1])

    def save(self, slot: int) -> dict:
        """A copy of one memory slot (2 x game + viewing seat)."""
        return {k: getattr(self.mem, k)[slot].clone() for k in ("tokens", "keys", "values", "count")}

    def load(self, slot: int, saved: dict) -> None:
        for k, v in saved.items():
            getattr(self.mem, k)[slot] = v

    @torch.no_grad()
    def watch(self, obs, rows: np.ndarray, seat: np.ndarray) -> None:
        """The viewer's own decisions `rows` (its replace requests) join the memory of its view."""
        if len(rows):
            b = {k: torch.from_numpy(np.ascontiguousarray(np.asarray(getattr(obs, k))[rows])).to(self.device) for k in INPUTS}
            self.net.forward(b, memory=self.mem, slots=torch.as_tensor(2 * rows + seat[rows], device=self.device))

    @torch.no_grad()
    def actions(self, env, obs, rows: np.ndarray, seat: np.ndarray, fallback: np.ndarray, stats: Counter) -> np.ndarray:
        """The clone's actions at its turn decisions `rows` (game slots); `fallback` where the odds name no legal one."""
        views = [env.snapshot(int(g), views=True).tensors(int(1 - seat[g]), oracle=True) for g in rows]
        b = {k: torch.from_numpy(np.stack([np.asarray(getattr(v, k)) for v in views])).to(self.device) for k in INPUTS}
        slots = torch.as_tensor(2 * rows + (1 - seat[rows]), device=self.device)
        odds = self.net.forward(b, memory=self.mem, slots=slots)["p_opp"].float().cpu().numpy()
        own_rows, own_ids, mask = np.asarray(obs.rows), np.asarray(obs.row_ids), np.asarray(obs.mask).astype(bool)
        out = fallback.copy()
        for j, g in enumerate(rows):
            perm = own_to_view(own_rows[g], own_ids[g], np.asarray(views[j].row_ids), self.lay)
            legal = np.flatnonzero(mask[g] & (perm >= 0))
            w = odds[j, perm[legal]].astype(np.float64) ** self.sharpen if len(legal) else np.zeros(0)
            if w.sum() > 1e-9:
                out[j] = legal[self.rng.choice(len(legal), p=w / w.sum())]
                stats["clone_actions"] += 1
            else:
                stats["clone_fallbacks"] += 1
        return out


class Brancher:
    """Game copies: every legal pair of actions of a turn, each played to the end in a second BatchEnv. A finisher
    plays both seats, or with "match" each seat is played by whoever held it in the game: a network with its
    memory of the game replayed, the clone with its memory of the other seat's view carried over."""

    def __init__(self, cfg: CollectConfig, lay: contract.Layout, nets: dict[str, model.Net], device, rng: np.random.Generator,
                 players: list[str] | tuple = ()) -> None:  # fmt: skip
        self.cfg, self.lay, self.nets, self.device, self.rng = cfg, lay, nets, device, rng
        self.names, self.weights = _weights(cfg.finishers)
        pool = [x for x in self.names if x != MATCH] + (list(players) if MATCH in self.names else [])
        self.builtin = list(dict.fromkeys(x for x in pool if x not in nets)) + ["random"]  # the last steps slots with no copy
        self.netnames = list(dict.fromkeys(x for x in pool if x in nets))
        self.gen = torch.Generator(device=device).manual_seed(cfg.seed + 1) if self.netnames else None
        self.stats: Counter = Counter()
        self.finished: Counter = Counter()  # copies played out, by who finished them
        self.seconds = 0.0
        self.mem: dict[str, tuple] = {}  # network kind -> (root memory, copies' memory), kept between runs
        self.cloner: Cloner | None = None

    def code(self, name: str) -> int:
        """A player's number in the copies: its builtin index, or -1 - its network's place in `netnames`."""
        return -1 - self.netnames.index(name) if name in self.nets else self.builtin.index(name)

    def label(self, root: dict) -> str:
        """Who finished a root's copies: the finisher, or with "match" the learner's opponent."""
        a, b = root["who"]
        if self.names[root["fin"]] != MATCH:
            return a
        if a == b:
            return f"{MATCH}:{a}"
        return f"{MATCH}:{b if a == self.cfg.learner else a if b == self.cfg.learner else a + '|' + b}"

    def root(self, env, g: int, s: int, mask: np.ndarray, store: Store, pos: int, seats: tuple = (), cloner: Cloner | None = None) -> dict | None:
        """Game g at the turn decision of seat s, the first seat asked this turn: its copy and the legal pairs.
        `seats`: the players of the game's two seats; `cloner`: the clone's turns, when one of them is the clone."""
        snap = env.snapshot(g, views=True)
        if tuple(snap.kinds()) != (KIND_TURN, KIND_TURN):
            return None
        legal = np.asarray(snap.masks()).astype(bool)
        mine = np.flatnonzero(legal[s] & mask.astype(bool))
        theirs = np.flatnonzero(legal[1 - s])
        if len(mine) * len(theirs) < 2:
            return None
        fin = int(self.rng.choice(len(self.names), p=self.weights))
        name = self.names[fin]
        who = (str(seats[0]), str(seats[1])) if name == MATCH else (name, name)
        root = {"g": g, "s": s, "snap": snap, "mine": mine, "theirs": theirs, "fin": fin, "who": who, "other": snap.tensors(1 - s, oracle=True)}
        # a network's memory of the game so far, per seat it plays; seat s's decision now is asked again in the copy
        root["hist"] = {k: store.history(g, k, pos if k == s else int(store.count[g, k])) for k in (0, 1) if who[k] in self.nets}
        if self.cfg.clone and cloner is not None:  # the clone's memory of the other seat's view; this turn's is in it at seat s
            root["clone"] = [(k, cloner.save(2 * g + 1 - k), k == s) for k in (0, 1) if who[k] == self.cfg.clone]
        return root

    @torch.no_grad()
    def run(self, roots: list[dict]) -> list[tuple[np.ndarray, np.ndarray]]:
        """-> per root (result [14, 14] for its seat s of (s's own action, the other's own action), played [14, 14])."""
        t0 = time.perf_counter()
        cfg, dev = self.cfg, self.device
        jobs = [(i, int(a), int(b)) for i, r in enumerate(roots) for a in r["mine"] for b in r["theirs"]]
        n_jobs, m = len(jobs), min(len(jobs), cfg.copy_slots)
        res = np.zeros((len(roots), ACTIONS, ACTIONS), np.float32)
        ok = np.zeros((len(roots), ACTIONS, ACTIONS), np.bool_)
        benv = cg.BatchEnv(cfg.teams, m, seed=int(self.rng.integers(1, 2**31 - 1)), max_steps=cfg.max_steps, threads=cfg.threads,
                           replace_before_rows=cfg.live_order, **_env_args(cfg, m))  # fmt: skip
        seeds = [int(self.rng.integers(1, 2**31 - 1)) for _ in roots]  # one per turn: every pair has the same luck
        kind_of = {x: str(self.nets[x].cfg) for x in self.netnames}  # one memory for all networks of a kind
        rootmem, bmem = {}, {}
        for x in self.netnames:
            on = [(i, k) for i, r in enumerate(roots) for k in (0, 1) if r["who"][k] == x]
            if not on:
                continue
            kd = kind_of[x]
            if kd not in self.mem:
                self.mem[kd] = (model.Cache(self.nets[x], 2 * len(roots), dev), model.Cache(self.nets[x], 2 * m, dev))
            rootmem[kd], bmem[kd] = self.mem[kd]
            rootmem[kd].grow(2 * len(roots))
            bmem[kd].grow(2 * m)
            model.replay(self.nets[x], rootmem[kd], [2 * i + k for i, k in on], [roots[i]["hist"][k] for i, k in on], dev)
        cloner = None
        if any(r.get("clone") for r in roots):
            if self.cloner is None:
                self.cloner = Cloner(self.nets[cfg.clone], m, dev, self.lay, cfg.seed + 3, cfg.clone_sharpen)
            cloner = self.cloner
            cloner.mem.grow(2 * m)
        idle = len(self.builtin) - 1
        job = np.full(m, -1, np.int64)
        phase = np.full(m, IDLE, np.int64)
        code = np.full((m, 2), idle, np.int64)  # per seat: builtin index; -1 - k: network k of netnames
        cl, skip = np.zeros((m, 2), np.bool_), np.zeros((m, 2), np.bool_)  # the clone's seats; its turn already in memory
        first, a_of, b_of = np.zeros(m, np.int64), np.zeros(m, np.int64), np.zeros(m, np.int64)
        queue = 0

        def start(slot: int) -> None:
            nonlocal queue
            i, a, b = jobs[queue]
            r = roots[i]
            benv.restore(slot, r["snap"], seeds[i])
            job[slot], phase[slot] = queue, NEED_A
            code[slot] = [self.code(x) for x in r["who"]]
            first[slot], a_of[slot], b_of[slot] = r["s"], a, b
            for k, x in enumerate(r["who"]):
                if x in self.nets:
                    bmem[kind_of[x]].copy_from(rootmem[kind_of[x]], [2 * i + k], [2 * slot + k])
            cl[slot], skip[slot] = False, False
            for k, saved, stepped in r.get("clone", ()):
                cloner.load(2 * slot + 1 - k, saved)
                cl[slot, k], skip[slot, k] = True, stepped
            queue += 1

        for slot in range(m):
            start(slot)
        left, sl = n_jobs, np.arange(m)
        while left > 0:
            seat, kind = (np.asarray(x).astype(np.int64) for x in benv.pending())
            player = np.where(phase == IDLE, idle, code[sl, seat])
            acts = np.asarray(benv.builtin_actions_multi(self.builtin, np.maximum(player, -1).astype(np.int32))).astype(np.int64)
            o = None
            for j, x in enumerate(self.netnames):
                rows = np.flatnonzero(player == -1 - j)
                if len(rows):  # every decision of a copy is a step of the network's memory, the two fixed ones too
                    o = benv.observe_tensors(oracle=True) if o is None else o
                    b = {k: torch.from_numpy(np.ascontiguousarray(np.asarray(getattr(o, k))[rows])).to(dev) for k in INPUTS}
                    out = self.nets[x].act(b, generator=self.gen, memory=bmem[kind_of[x]], slots=torch.as_tensor(2 * rows + seat[rows], device=dev))
                    acts[rows] = out["action"].cpu().numpy()
                    self.stats["model_decisions"] += len(rows)
            if cloner is not None:
                busy = phase != IDLE
                rows = np.flatnonzero(busy & cl[sl, seat] & (kind == KIND_TURN) & ~skip[sl, seat])
                watch = np.flatnonzero(busy & cl[sl, 1 - seat] & (kind != KIND_TURN))
                if len(rows) or len(watch):
                    o = benv.observe_tensors(oracle=True) if o is None else o
                if len(rows):
                    acts[rows] = cloner.actions(benv, o, rows, seat, acts[rows], self.stats)
                cloner.watch(o, watch, seat)
                skip[sl, seat] = False
            need_a, need_b = phase == NEED_A, phase == NEED_B
            legal = np.asarray(benv.masks()).astype(bool)
            put_a = need_a & (seat == first) & legal[sl, a_of]
            put_b = need_b & (seat == 1 - first) & (kind == KIND_TURN) & legal[sl, b_of]
            acts[put_a], acts[put_b] = a_of[put_a], b_of[put_b]
            benv.act(acts)
            self.stats["steps"] += m
            lab = benv.labels()
            valid, refused = np.asarray(lab.valid).astype(bool), np.asarray(lab.refused).astype(bool)
            # no pair: an action the copy does not offer; a first action that is refused, or that completes the turn
            # alone because the other seat is not asked (its label is then in at once); a refused second action
            bad = (need_a & ~put_a) | (need_b & ~put_b) | (put_a & valid[sl, first]) | (put_b & valid[sl, 1 - first] & refused[sl, 1 - first])
            phase[put_a & ~bad], phase[put_b & ~bad] = NEED_B, RUN
            phase[bad] = IDLE
            left -= int(bad.sum())
            self.stats["void"] += int(bad.sum())
            r = benv.results()
            done = np.flatnonzero(np.asarray(r.done))
            for slot in done:
                if phase[slot] == RUN:
                    i, a, b = jobs[job[slot]]
                    if r.truncated[slot]:
                        self.stats["unfinished"] += 1
                    else:
                        w = int(r.winner[slot])
                        r0 = 0.0 if w < 0 else (1.0 if w == 0 else -1.0)
                        res[i, a, b], ok[i, a, b] = (r0 if roots[i]["s"] == 0 else -r0), True
                        self.finished[self.label(roots[i])] += 1
                    left -= 1
                elif phase[slot] != IDLE:  # the game ended before the pair was in
                    self.stats["void"] += 1
                    left -= 1
                if queue < n_jobs:
                    start(int(slot))
                else:
                    phase[slot], code[slot], cl[slot] = IDLE, idle, False
        self.stats["roots"] += len(roots)
        self.stats["pairs"] += n_jobs
        self.stats["played"] += int(ok.sum())
        self.seconds += time.perf_counter() - t0
        return [(res[i], ok[i]) for i in range(len(roots))]


def _to_view(res: np.ndarray, ok: np.ndarray, perm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cells indexed [own action, the other's own action] -> [own action, the other's action as we number it]."""
    out, out_ok = np.zeros_like(res), np.zeros_like(ok)
    cols = np.flatnonzero(perm >= 0)
    out[:, perm[cols]], out_ok[:, perm[cols]] = res[:, cols], ok[:, cols]
    return out, out_ok


def _one(t) -> dict:
    """A champions_gym.Tensors without an N axis as a row."""
    return {k: np.asarray(getattr(t, k)) for k in data.OBS_KEYS}


def collect(cfg: CollectConfig, out_dir: Path | str, net: model.Net | None = None, device="cpu", log=print,
            nets: dict[str, model.Net] | None = None) -> dict:  # fmt: skip
    """Plays and writes `cfg.games` games as shards in `out_dir`. `net` is the player "model"; `nets` are further
    networks by player name. -> the run's counts and timings."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lay = contract.layout()
    n = cfg.envs
    nets = dict(nets or {})
    if net is not None:
        nets[MODEL] = net
    net = nets.get(MODEL)
    names, weights = _weights(cfg.players)
    if cfg.learner and cfg.learner not in names:
        names, weights = [*names, cfg.learner], np.append(weights, 0.0)
    fin_names, _ = _weights(cfg.finishers)
    if net is None and (MODEL in names or (cfg.branch_per_game > 0 and MODEL in fin_names)):
        raise ValueError("the model is named as a player or finisher but no network was given")
    for x in nets.values():
        x.eval()
    rng = np.random.default_rng(cfg.seed)
    env = cg.BatchEnv(cfg.teams, n, seed=cfg.seed, max_steps=cfg.max_steps, threads=cfg.threads, replace_before_rows=cfg.live_order,
                      **_env_args(cfg, n))  # fmt: skip
    builtin = [x for x in names if x not in nets] + ["random"]  # the last steps slots done with their share
    to_builtin = np.asarray([builtin.index(x) if x not in nets else -1 for x in names], np.int64)
    learner = names.index(cfg.learner) if cfg.learner else -1
    if cfg.agent_weights is not None and learner < 0:
        raise ValueError("agent_weights need a learner: its seat draws from them")
    clone = names.index(cfg.clone) if cfg.clone else -1
    if clone >= 0 and cfg.clone not in nets:
        raise ValueError(f"the clone {cfg.clone!r} is a player but no network of that name was given")
    cloner = Cloner(nets[cfg.clone], n, device, lay, cfg.seed + 2, cfg.clone_sharpen) if clone >= 0 else None

    def draw(slots: np.ndarray) -> np.ndarray:
        """[k, 2]: the two players of new games in these slots."""
        k = len(slots)
        a = rng.choice(len(names), size=(k, 2), p=weights).astype(np.int8)
        if learner >= 0:  # the gym's agent seat when the learner's seat has teams of its own
            if cfg.agent_weights is not None:
                a[np.arange(k), slots % 2 if cfg.balanced_seats else 0] = learner
            else:
                a[np.arange(k), rng.integers(0, 2, k)] = learner
        return a

    actor = draw(np.arange(n))
    quota = np.asarray([cfg.games // n + (1 if g < cfg.games % n else 0) for g in range(n)])
    recorded = np.zeros(n, np.int64)
    store = Store(n)
    game_id = cfg.seed * 10**9 + np.arange(n, dtype=np.int64)
    next_id = n
    shared: dict = {}  # one cache for all networks of a kind: a seat of a game is played by one of them throughout
    mems = {}
    for i, x in enumerate(names):
        if x in nets:
            kind = str(nets[x].cfg)
            if kind not in shared:
                shared[kind] = model.Cache(nets[x], 2 * n, device)
            mems[i] = shared[kind]
    gen = torch.Generator(device=device).manual_seed(cfg.seed) if nets else None
    table = builds.BuildTable() if cfg.heuristic_per_seat > 0 else None
    battles: dict[tuple[int, int], list] = {}  # (g, seat) -> [(Battle, View)] by the seat's decision count
    heur_open: dict[tuple[int, int, int], dict] = {}  # (g, seat, decision) -> heuristic sequence awaiting its label
    heur_done: dict[int, list[dict]] = {}  # g -> labelled heuristic sequences waiting for the game's result
    brancher = Brancher(cfg, lay, nets, device, rng, names) if cfg.branch_per_game > 0 else None
    turn_seen = np.full((n, 2), -1, np.int64)
    other_cf: dict[int, tuple] = {}  # g -> the second seat's cells of a copied turn, waiting for its row
    perm_check: dict[int, tuple] = {}  # g -> (seat, decision, perm, step): to check the numbering against the labels
    turn_rate, decision_rate = 9.0, 12.0  # running means per game, so about the asked number is drawn
    ready: list[dict] = []
    ready_games = shards = step = 0
    stats: Counter = Counter()
    totals: Counter = Counter()
    ar = np.arange(n)
    t0 = time.perf_counter()
    meta = {"players": names, "finishers": fin_names, "config": asdict(cfg), "cg": contract.cg_contract(), "fill": "oracle"}

    pending: list[dict] = []  # copied turns whose copies are not played yet
    writer = ThreadPoolExecutor(1)  # shards are compressed beside the games
    written: list = []

    def play_copies() -> None:
        if not pending:
            return
        for root, (res, ok) in zip(pending, brancher.run(pending), strict=True):
            for cell, (r, k) in zip(root["cells"], (_to_view(res, ok, root["perm_s"]), _to_view(-res.T, ok.T, root["perm_o"])), strict=True):
                cell.update(res=r, ok=k)
        pending.clear()

    def save(path: Path, seqs: list[dict], shard: int, games: int) -> dict:
        info = data.save(path, seqs, meta)
        info.update(shard=shard, games=games, seconds=round(time.perf_counter() - t0, 1))
        with open(out_dir / "metrics.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(info) + "\n")
        log(f"shard {shard}: {info}")
        return info

    def write() -> None:
        nonlocal ready, ready_games, shards
        if not ready:
            return
        play_copies()
        for q in ready:
            q["cf"] = [(t, cell["res"], cell["ok"], f) for (t, cell, f) in q["cf"] if cell]
        written.append(writer.submit(save, out_dir / f"shard-{cfg.seed:04d}-{shards:05d}.npz", ready, shards, ready_games))
        ready, ready_games, shards = [], 0, shards + 1

    while int(recorded.sum()) < cfg.games:
        obs = env.observe_tensors(oracle=True)
        seat, kind = np.asarray(obs.seat).astype(np.int64), np.asarray(obs.kind)
        teams_now = np.asarray(env.team_ids()).astype(np.int64)
        live = recorded < quota
        who = actor[ar, seat]
        player = np.where(live, to_builtin[who], len(builtin) - 1)
        acts = np.asarray(env.builtin_actions_multi(builtin, player.astype(np.int32))).astype(np.int64)
        logp, value = np.zeros(n, np.float32), np.zeros(n, np.float32)
        for i, mem in mems.items():
            rows = np.flatnonzero((player < 0) & (who == i))
            if len(rows):
                b = {k: torch.from_numpy(np.ascontiguousarray(np.asarray(getattr(obs, k))[rows])).to(device) for k in INPUTS}
                out = nets[names[i]].act(b, generator=gen, memory=mem, slots=torch.as_tensor(2 * rows + seat[rows], device=device))
                acts[rows], logp[rows], value[rows] = (out[k].cpu().numpy() for k in ("action", "logp", "value"))
        if cloner is not None:
            rows = np.flatnonzero(live & (who == clone) & (kind == KIND_TURN))
            if len(rows):
                acts[rows] = cloner.actions(env, obs, rows, seat, acts[rows], stats)
            cloner.watch(obs, np.flatnonzero(live & (actor[ar, 1 - seat] == clone) & (kind != KIND_TURN)), seat)
        pos = store.add(obs, seat, who, logp, value)

        if table is not None:  # a heuristic-build sequence: this decision and the seat's earlier ones, one guess
            vs = builds.views(env.observe_tensors(), lay)
            mine = live if learner < 0 else live & (who == learner)
            for g in np.flatnonzero(mine):
                battles.setdefault((int(g), int(seat[g])), []).append((env.battle(int(g)), vs[g]))
            for g in np.flatnonzero(mine & (rng.random(n) < cfg.heuristic_per_seat / decision_rate)):
                g, s = int(g), int(seat[g])
                guess = table.guess(vs[g])
                keep = np.flatnonzero(~store.a["refused"][g, s, : pos[g] + 1])
                made = [cg.tensors(battles[(g, s)][k][0], opp_sets=table.one(guess, battles[(g, s)][k][1]), return_fallbacks=True) for k in keep]
                ones = [_one(t) for t, _ in made]
                seq = {k: np.stack([o[k] for o in ones]) for k in data.OBS_KEYS}
                seq["fallbacks"] = np.asarray([f for _, f in made], np.int16)
                heur_open[(g, s, int(obs.decision[g]))] = seq
                stats["heuristic_rows"] += len(made)
                stats["heuristic_fallbacks"] += int(seq["fallbacks"][-1])

        if brancher is not None:
            for g in np.flatnonzero((kind == KIND_TURN) & live):
                g, s = int(g), int(seat[g])
                turn = env.battle(g).turn
                first = turn_seen[g, 1 - s] != turn
                turn_seen[g, s] = turn
                waiting = other_cf.pop(g, None)
                if not first:
                    if waiting is not None and waiting[:2] == (turn, s):
                        store.cf.setdefault((g, s), []).append((int(pos[g]), *waiting[2:]))
                elif rng.random() < cfg.branch_per_game / turn_rate:
                    root = brancher.root(env, g, s, np.asarray(obs.mask[g]), store, int(pos[g]), (names[actor[g, 0]], names[actor[g, 1]]), cloner)
                    if root is not None:
                        o = root["other"]
                        own_rows, own_ids = np.asarray(obs.rows[g]), np.asarray(obs.row_ids[g])
                        # the other's actions, as s numbers them
                        root["perm_s"] = own_to_view(np.asarray(o.rows), np.asarray(o.row_ids), own_ids, lay)
                        root["perm_o"] = own_to_view(own_rows, own_ids, np.asarray(o.row_ids), lay)
                        root["cells"] = ({}, {})  # this seat's row and the other's: filled when the copies are played
                        store.cf.setdefault((g, s), []).append((int(pos[g]), root["cells"][0], root["fin"]))
                        other_cf[g] = (turn, 1 - s, root["cells"][1], root["fin"])
                        perm_check[g] = (s, int(obs.decision[g]), root["perm_s"], step)
                        pending.append(root)
            if len(pending) >= cfg.copy_batch:
                play_copies()

        env.act(acts)
        lab = env.labels()
        store.label(lab, stats)
        valid, refused = np.asarray(lab.valid).astype(bool), np.asarray(lab.refused).astype(bool)
        for g, (s, d, perm, made) in list(perm_check.items()):
            if valid[g, s] and int(lab.decision[g, s]) == d:
                if valid[g, 1 - s] and not refused[g, s] and not refused[g, 1 - s] and not lab.opp_forced[g, s]:
                    stats["numbering_checked"] += 1
                    stats["numbering_wrong"] += int(perm[int(lab.own_action[g, 1 - s])] != int(lab.opp_action[g, s]))
                del perm_check[g]
            elif step - made > 3:
                del perm_check[g]
        for key in [k for k in heur_open if valid[k[0], k[1]] and int(lab.decision[k[0], k[1]]) == k[2]]:
            seq = heur_open.pop(key)
            g, s, _ = key
            if refused[g, s]:
                continue
            t = len(seq["kind"])
            for k, dt in LABEL_DTYPES.items():
                seq[k] = np.zeros(t, dt)
                seq[k][-1] = np.asarray(getattr(lab, k))[g, s]
            for k, (shape, dt) in TRUE_SHAPES.items():
                seq[k] = np.zeros((t, *shape), dt)
                seq[k][-1] = np.asarray(getattr(lab, k))[g, s]
            seq["labelled"] = np.arange(t) == t - 1
            seq["actor"] = np.full(t, actor[g, s], np.int8)
            seq["logp"], seq["value_pred"] = np.zeros(t, np.float32), np.zeros(t, np.float32)
            seq.update(seq_seat=s, seq_fill=1)
            heur_done.setdefault(g, []).append(seq)

        r = env.results()
        for g in np.flatnonzero(np.asarray(r.done)):
            g = int(g)
            if live[g]:
                w, lengths = int(r.winner[g]), []
                for s in (0, 1):
                    seq = store.take(g, s, stats)
                    if seq is not None:
                        seq.update(seq_seat=s, seq_fill=0)
                        lengths.append(len(seq["kind"]))
                    for q in ([seq] if seq is not None else []) + [h for h in heur_done.get(g, ()) if h["seq_seat"] == s]:
                        q.update(seq_game=int(game_id[g]), seq_outcome=0.0 if w < 0 else (1.0 if w == s else -1.0), seq_truncated=bool(r.truncated[g]),
                                 seq_turns=int(r.turns[g]), seq_team=(teams_now[g, s], teams_now[g, 1 - s]), seq_actor=(actor[g, s], actor[g, 1 - s]))  # fmt: skip
                        q.setdefault("cf", [])
                        if "fallbacks" not in q or q["seq_fill"] == 0:
                            q["fallbacks"] = np.zeros(len(q["kind"]), np.int16)
                        ready.append(q)
                recorded[g] += 1
                ready_games += 1
                stats["games"] += 1
                stats["truncated"] += int(bool(r.truncated[g]))
                stats["ties"] += int(w < 0 and not r.truncated[g])
                stats["turns"] += int(r.turns[g])
                turn_rate += 0.02 * (int(r.turns[g]) - turn_rate)
                if lengths:
                    decision_rate += 0.02 * (float(np.mean(lengths)) - decision_rate)
            store.reset(g)
            turn_seen[g] = -1
            other_cf.pop(g, None)
            heur_done.pop(g, None)
            for s in (0, 1):
                battles.pop((g, s), None)
            for key in [k for k in heur_open if k[0] == g]:
                del heur_open[key]
            actor[g] = draw(np.asarray([g]))[0]
            game_id[g] = cfg.seed * 10**9 + next_id
            next_id += 1
            for mem in shared.values():
                mem.reset([2 * g, 2 * g + 1])
            if cloner is not None:
                cloner.reset(g)
        if ready_games >= cfg.shard_games:
            write()
        step += 1
    write()
    for job in written:
        info = job.result()
        for k in ("rows", "sequences", "branched_rows", "pairs"):
            totals[k] += info[k]
        totals["mb"] += info["mb"]
    writer.shutdown()
    took = time.perf_counter() - t0
    out = {"games": int(stats["games"]), "seconds": round(took, 1), "shards": shards, **{k: totals[k] for k in ("rows", "sequences", "branched_rows", "pairs")},
           "mb": round(totals["mb"], 1), "games_per_s": round(stats["games"] / took, 2), "rows_per_s": round(totals["rows"] / took, 1),
           "mean_turns": round(stats["turns"] / max(stats["games"], 1), 2), "stats": dict(stats)}  # fmt: skip
    if brancher is not None:
        b = brancher.stats
        out["copies"] = {**dict(b), "seconds": round(brancher.seconds, 1), "pairs_per_turn": round(b["pairs"] / max(b["roots"], 1), 1),
                         "copied_turns_per_s": round(b["roots"] / max(brancher.seconds, 1e-9), 2),
                         "ms_per_copied_turn": round(1000 * brancher.seconds / max(b["roots"], 1), 1), "finished": dict(brancher.finished)}  # fmt: skip
    (out_dir / "collect.json").write_text(json.dumps({"config": asdict(cfg), "result": out, "meta": meta}, indent=1), encoding="utf-8")
    return out

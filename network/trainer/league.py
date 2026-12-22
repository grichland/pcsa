"""League training.

Each iteration the learner holds one seat of every game, by default against its earlier snapshots (more games
against those it loses to). PPO on the outcome: GAE from the value head, one lambda-return target for the value,
the played cell and row. A heuristic-build row takes its true-build twin's advantage and return, its policy term
weighted by pi(a | heuristic) / pi(a | true), capped.

Against the clone (the owner, 18 Dec 2026): `clone` names a network tuned on what real opponents did; it plays the
other seat's turns from its odds of the opponent's action (collect.Cloner). With `agent_teams` the learner plays
the teams file's last teams (ours) from seat 0 against the teams before them (the ladder teams, bringing what they
brought when `picker` says "observed"), and with `team_focus` the opposing teams it loses to are drawn more often.

`fixed` networks are frozen opponents for the whole run, played like snapshots but never dropped. With `focus_all`
every opponent (scripted, clone, fixed, snapshot) shares the games left by `self_share` by its PFSP weight."""

from __future__ import annotations

import copy
import json
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

import champions_gym as cg

from pcsa.network.scorer import decide
from trainer import collect, data, evaluate, losses, train, workers
from pcsa.network.scorer.contract import ACTIONS, INPUTS
from pcsa.network.scorer.model import Net

LEARNER = collect.MODEL
CLONE = collect.CLONE
EXTRA = ("advantage", "pg_weight")


@dataclass(frozen=True)
class LeagueConfig:
    iterations: int = 200
    games: int = 9000  # per iteration
    envs: int = 512  # games in flight, per collector
    threads: int = 8  # the gym's threads, per collector
    collectors: int = 3  # collector processes side by side (workers.py); 1: in this process
    self_share: float = 0.0  # games against the learner as it is now (both seats are then trained on)
    snapshot_share: float = 1.0  # games against earlier snapshots; the scripted players in `builtin` get the rest
    builtin: tuple = ()  # (name, weight) of scripted players as opponents; empty: none
    snapshot_every: int = 10  # iterations between snapshots
    keep: int = 5  # snapshots kept: beyond this the one the learner beats most often is dropped
    evict_min_games: int = 100  # a snapshot is not dropped on fewer games than this while another has that many
    alpha: float = 1.5  # a snapshot's weight is (1 - win rate against it) ** alpha
    floor: float = 0.05  # no weight below this share of the largest
    window: int = 300  # games a record remembers
    prior_games: float = 10.0  # a record is shrunk toward 0.5 by this many games
    epochs: int = 3
    minibatch: int = 6144  # decisions per step, in whole sequences
    lr: float = 5e-5
    lr_end: float = 0.0  # >0: the rate falls linearly to this over lr_decay_iterations after lr_decay_start
    lr_decay_start: int = 0  # the last iteration at the full rate
    lr_decay_iterations: int = 50
    lr_warmup_iterations: int = 0  # >0: the rate rises linearly from lr_warmup_start (iteration 1) to lr (this iteration)
    lr_warmup_start: float = 0.0
    max_grad_norm: float = 1.0
    tau_lr_mult: float = 10.0
    learn_tau: bool = True
    gamma: float = 1.0
    lam: float = 0.95
    normalise_advantage: bool = True
    heuristic_per_seat: float = 1.0  # heuristic rows per learner seat per game: about 9% of trained rows
    weight_max: float = 2.0  # cap on a heuristic row's policy weight
    branch_per_game: float = 0.25  # copied turns per game
    finishers: tuple = (("tower", 0.8), (LEARNER, 0.2))  # who plays the copies to the end; "match": the game's own players
    copy_slots: int = 1024  # copies played at once (each of several collectors plays half): their memory is 2 x this
    eval_every: int = 10  # iterations between evaluations (and kept checkpoints); 0 = none
    eval_games: int = 300
    eval_opponents: tuple = ()  # empty: every scripted player of the gym (cg.BUILTIN_PLAYERS)
    eval_time_limit: float = 120.0  # seconds per evaluation line
    seed: int = 7
    teams: str = "ladder"  # the teams games are played with: "ladder" (trainer/data/seen_teams.json: only the teams
    # pcsa met on the Reg M-D ladder, tools/builds_export.py), "seen" (trainer/data/teams.json: the gym's pool, then
    # those ladder teams), "pool" (the gym's shipped pool), or a teams file
    seen_share: float = 0.0  # with teams "seen": the share of each seat's team draws that are a ladder team
    # (trainer/data/seen_teams.json); 0: every team of the file is equally likely
    clone: str = ""  # a checkpoint tuned on real opponents' turns (finetune_live.py): the opponent "clone"; empty: none
    clone_share: float = 1.0  # with a clone: its share of the learner's games (snapshot_share and builtin as before)
    clone_sharpen: float = 1.0  # the clone's odds to this power before its action is drawn
    agent_teams: int = 0  # >0: the last N teams of the teams file are the learner's alone (it is seat 0 of every game)
    # and the teams before them the other seat's alone; 0: both seats draw from the whole file
    picker: str = ""  # who picks the three at team preview, the gym's names: one for both seats, or "a,b" for seat 0
    # and seat 1 ("random,observed:tower": ours at random, theirs as they were seen to bring); empty: random
    team_focus: float = 0.0  # with agent_teams: an opposing team is drawn in proportion to (1 - the learner's win
    # rate against it) ** team_focus; 0: every opposing team equally often
    team_floor: float = 0.1  # no opposing team's weight below this share of the largest
    team_window: int = 30  # games a team's record remembers
    team_prior: float = 4.0  # a team's record is shrunk toward 0.5 by this many games
    fixed: tuple = ()  # (name, checkpoint) of frozen opponents kept all run, in snapshot_share with the snapshots
    focus_all: bool = False  # every opponent's share from its PFSP weight (alpha, floor), together; self_share as given
    loss: losses.LossConfig = field(default_factory=lambda: losses.LossConfig(bc=False))


SEEN_TEAMS = Path(__file__).resolve().parent / "data" / "teams.json"
LADDER_TEAMS = SEEN_TEAMS.parent / "seen_teams.json"  # the ladder teams alone: the end of SEEN_TEAMS


def teams_file(cfg: LeagueConfig) -> str | None:
    """The teams file of `cfg.teams` for the gym (None: its shipped pool); "seen" falls back to the pool until
    make_seen_teams.py has written trainer/data/teams.json. "ladder" never falls back: training on the pool instead
    of the ladder teams is refused, not done quietly."""
    if cfg.teams == "ladder":
        if not LADDER_TEAMS.exists():
            raise FileNotFoundError(f"{LADDER_TEAMS} is missing: run tools/builds_export.py (or train with --teams seen or pool)")
        return str(LADDER_TEAMS)
    if cfg.teams == "pool" or (cfg.teams == "seen" and not SEEN_TEAMS.exists()):
        return None
    return str(SEEN_TEAMS) if cfg.teams == "seen" else cfg.teams


def team_weights(cfg: LeagueConfig) -> tuple[float, ...] | None:
    """One weight per team of the seen-teams file, so that `cfg.seen_share` of each seat's draws is a ladder team
    and the rest one of the gym's pool (None: uniform draws). The ladder teams must be the file's last teams, as
    make_seen_teams.py writes them."""
    if cfg.seen_share <= 0:
        return None
    if cfg.seen_share >= 1:
        raise ValueError(f"seen_share {cfg.seen_share}: below 1 (--teams ladder trains on the ladder teams alone)")
    if teams_file(cfg) != str(SEEN_TEAMS):
        raise ValueError(f"seen_share needs --teams seen and {SEEN_TEAMS} (teams is {cfg.teams!r})")
    every = json.loads(SEEN_TEAMS.read_text(encoding="utf-8"))
    ladder = json.loads(LADDER_TEAMS.read_text(encoding="utf-8"))
    n, k = len(every), len(ladder)
    if not 0 < k < n or every[n - k :] != ladder:
        raise ValueError(f"{SEEN_TEAMS.name} does not end with the {k} teams of {LADDER_TEAMS.name}: run make_seen_teams.py again")
    return tuple([(1 - cfg.seen_share) / (n - k)] * (n - k) + [cfg.seen_share / k] * k)


def pfsp(win_rates: np.ndarray, alpha: float, floor: float) -> np.ndarray:
    """Shares from win rates: (1 - p) ** alpha, floored at `floor` x the largest, normalised."""
    w = (1.0 - np.clip(win_rates, 0.0, 1.0)) ** alpha
    w = np.maximum(w, floor * max(float(w.max()), 1e-12))
    return w / w.sum()


class League:
    """The snapshots, and the learner's record against every opponent (1 won, 0 lost, 0.5 drawn)."""

    def __init__(self, cfg: LeagueConfig, out_dir: Path | None = None) -> None:
        self.cfg, self.out_dir = cfg, out_dir
        self.nets: dict[str, Net] = {}  # the snapshots
        self.fixed: dict[str, Net] = {}
        self.records: dict[str, deque] = {}
        self.teams: dict[int, deque] = {}  # the learner's results by the opposing team's place in the teams file

    def team_rate(self, team: int) -> float:
        k, res = self.cfg.team_prior, self.teams.get(team, ())
        return (sum(res) + 0.5 * k) / (len(res) + k)

    def team_weights(self, count: int, base: tuple | None = None) -> tuple[tuple[float, ...], tuple[float, ...]] | None:
        """(the learner's seat's weights, the other seat's) over the `count` teams of the file, or None without
        `agent_teams` and `team_focus`. The other seat's follow `team_focus`. Without `agent_teams` both seats draw
        from the whole file, the learner's by `base` (None: uniform), the other's by `base` x the focus weight."""
        own = self.cfg.agent_teams
        if own <= 0:
            if self.cfg.team_focus <= 0 or count <= 0:
                return None
            b = np.ones(count) if base is None else np.asarray(base, np.float64)
            return tuple(float(x) for x in b), tuple(float(x) for x in b * self._focus(count))
        if not 0 < own < count - 1:
            raise ValueError(f"agent_teams {own}: the file has {count} teams and the other seat needs two or more")
        other = count - own
        return (0.0,) * other + (1.0,) * own, tuple(float(x) for x in self._focus(other)) + (0.0,) * own

    def _focus(self, count: int) -> np.ndarray:
        """The first `count` teams' weights by `team_focus` (mean 1; all 1 without it)."""
        if self.cfg.team_focus <= 0:
            return np.ones(count)
        return pfsp(np.asarray([self.team_rate(t) for t in range(count)]), self.cfg.team_focus, self.cfg.team_floor) * count

    def rate(self, name: str) -> float:
        k, res = self.cfg.prior_games, self.records.get(name, ())
        return (sum(res) + 0.5 * k) / (len(res) + k)

    def add(self, net: Net, name: str, save: bool = True) -> str | None:
        """A frozen copy of `net` joins. -> the snapshot dropped to make room, if any."""
        self.nets[name] = copy.deepcopy(net).eval().requires_grad_(False)
        self.records.setdefault(name, deque(maxlen=self.cfg.window))
        if save and self.out_dir is not None:
            train.save(Path(self.out_dir) / f"snapshot-{name}.pt", net, None, {"snapshot": name})
        if len(self.nets) <= self.cfg.keep:
            return None
        old = [n for n in self.nets if n != name]  # never the newcomer, which has no record yet
        judged = [n for n in old if len(self.records[n]) >= self.cfg.evict_min_games] or old
        gone = max(judged, key=self.rate)
        del self.nets[gone]
        return gone

    def load_fixed(self, device) -> None:
        """The `fixed` networks, frozen, each with a record of its own."""
        taken = {LEARNER, CLONE, *self.nets, *(n for n, _ in self.cfg.builtin), *cg.BUILTIN_PLAYERS}
        for name, path in self.cfg.fixed:
            if name in taken or name.startswith("snap-") or name in self.fixed:
                raise ValueError(f"fixed opponent {name!r}: the name is taken")
            self.fixed[name] = train.load(path, device)[0].eval().requires_grad_(False)
            self.records.setdefault(name, deque(maxlen=self.cfg.window))

    def players(self) -> tuple:
        """(name, share) of the learner's opponents in the next collection."""
        cfg = self.cfg
        out = [(LEARNER, cfg.self_share)]
        if cfg.focus_all:
            names = ([CLONE] if cfg.clone else []) + [n for n, _ in cfg.builtin] + list(self.fixed) + list(self.nets)
            if names:
                w = pfsp(np.asarray([self.rate(n) for n in names]), cfg.alpha, cfg.floor)
                out += [(n, max(1.0 - cfg.self_share, 0.0) * float(x)) for n, x in zip(names, w, strict=True)]
        else:
            clone = cfg.clone_share if cfg.clone else 0.0
            if clone > 0:
                out.append((CLONE, clone))
            names = list(self.nets) + list(self.fixed)
            if names:
                w = pfsp(np.asarray([self.rate(n) for n in names]), cfg.alpha, cfg.floor)
                out += [(n, cfg.snapshot_share * float(x)) for n, x in zip(names, w, strict=True)]
            total = sum(w for _, w in cfg.builtin)
            left = max(1.0 - cfg.self_share - cfg.snapshot_share - clone, 0.0)
            out += [(n, left * w / total) for n, w in cfg.builtin]
        out = [(n, w) for n, w in out if w > 0]
        whole = sum(w for _, w in out)
        return tuple((n, w / whole) for n, w in out)

    def record(self, d: dict, learner: int, file_index: np.ndarray | None = None) -> dict:
        """Adds the loaded games' results. -> this collection's (score, games) per opponent. With `file_index`
        (the gym's pool index -> place in the teams file) the results are also kept by opposing team."""
        now: dict = {}
        for i in d["sequence_of"]:
            me, other = (int(x) for x in d["seq_actor"][i])
            if d["seq_fill"][i] != 0 or me != learner or other == learner:
                continue
            name, score = d["players"][other], 0.5 * (float(d["seq_outcome"][i]) + 1.0)
            self.records.setdefault(name, deque(maxlen=self.cfg.window)).append(score)
            s, g = now.get(name, (0.0, 0))
            now[name] = (s + score, g + 1)
            if file_index is not None:
                team = int(file_index[int(d["seq_team"][i][1])])
                self.teams.setdefault(team, deque(maxlen=self.cfg.team_window)).append(score)
        return now

    def team_summary(self, worst: int = 8, min_games: int = 8) -> dict:
        """How the learner stands against the opposing teams it has met `min_games` times or more."""
        met = {t: (sum(r) / len(r), len(r)) for t, r in self.teams.items() if len(r) >= min_games}
        rates = np.asarray([r for r, _ in met.values()])
        low = sorted(met.items(), key=lambda kv: kv[1][0])[:worst]
        return {"teams_met": len(self.teams), "teams_judged": len(met), "mean": round(float(rates.mean()), 3) if len(met) else None,
                "lowest": round(float(rates.min()), 3) if len(met) else None, "below_half": int((rates < 0.5).sum()),
                "below_60": int((rates < 0.6).sum()), "worst": [[t, round(r, 2), g] for t, (r, g) in low]}  # fmt: skip

    def state(self) -> dict:
        return {"snapshots": list(self.nets), "records": {n: list(r) for n, r in self.records.items()},
                "teams": {str(t): list(r) for t, r in self.teams.items()}}  # fmt: skip

    def restore(self, state: dict, device) -> None:
        for name in state["snapshots"]:
            net, _ = train.load(Path(self.out_dir) / f"snapshot-{name}.pt", device)
            self.nets[name] = net.eval().requires_grad_(False)
        self.records = {n: deque(r, maxlen=self.cfg.window) for n, r in state["records"].items()}
        self.teams = {int(t): deque(r, maxlen=self.cfg.team_window) for t, r in state.get("teams", {}).items()}


def returns(d: dict, learner: int, gamma: float, lam: float) -> dict:
    """Sets `advantage`, `target`, `valid` and `pg_weight` on the loaded games: GAE over each true-build sequence of
    the learner, from the values stored when it played and the game's outcome. No other row is trained on."""
    n = len(d["kind"])
    values = d["value_pred"].numpy()
    adv, target, valid = np.zeros(n, np.float32), np.zeros(n, np.float32), np.zeros(n, np.float32)
    seqs = 0
    for rows, i in zip(d["sequences"], d["sequence_of"], strict=True):
        if d["seq_fill"][i] != 0 or int(d["seq_actor"][i][0]) != learner:
            continue
        v = values[rows]
        delta = gamma * np.append(v[1:], 0.0) - v
        delta[-1] += float(d["seq_outcome"][i])
        a, run = np.zeros_like(delta), 0.0
        for t in range(len(rows) - 1, -1, -1):
            run = delta[t] + gamma * lam * run
            a[t] = run
        adv[rows], target[rows], valid[rows] = a, a + v, 1.0
        seqs += 1
    d["advantage"], d["target"], d["valid"] = torch.from_numpy(adv), torch.from_numpy(target), torch.from_numpy(valid)
    d["pg_weight"] = torch.ones(n)
    return {"true_rows": int(valid.sum()), "true_sequences": seqs, "explained": _explained(target[valid > 0], values[valid > 0])}


def _explained(target: np.ndarray, value: np.ndarray) -> float:
    """Share of the returns' variance the stored values explain."""
    var = float(target.var()) if len(target) else 0.0
    return 0.0 if var <= 0 else 1.0 - float((target - value).var()) / var


@torch.no_grad()
def heuristic_rows(net: Net, d: dict, learner: int, weight_max: float, device, minibatch: int = 4096) -> dict:
    """The last row of each heuristic-build sequence of the learner becomes a trained row: the advantage and return
    of the same decision's true-build row, the network's present log-probability of the action under the heuristic
    fill as the old one, and the policy weight min(weight_max, pi(a | heuristic) / pi(a | true))."""
    decision = d["decision"].numpy()
    at: dict = {}
    for rows, i in zip(d["sequences"], d["sequence_of"], strict=True):
        if d["seq_fill"][i] == 0 and int(d["seq_actor"][i][0]) == learner:
            g, s = int(d["seq_game"][i]), int(d["seq_seat"][i])
            for r, dec in zip(rows, decision[rows], strict=True):
                at[(g, s, int(dec))] = int(r)
    heur, last, true, unmatched = [], [], [], 0
    for rows, i in zip(d["sequences"], d["sequence_of"], strict=True):
        if d["seq_fill"][i] != 1 or int(d["seq_actor"][i][0]) != learner:
            continue
        t = at.get((int(d["seq_game"][i]), int(d["seq_seat"][i]), int(decision[rows[-1]])))
        if t is None:
            unmatched += 1
            continue
        heur.append(rows)
        last.append(int(rows[-1]))
        true.append(t)
    out = {"heuristic_rows": len(heur), "heuristic_unmatched": unmatched, "heuristic_history_rows": int(sum(len(r) for r in heur))}
    if not heur:
        return out
    net.eval()
    logp = torch.zeros(len(d["kind"]))
    for picked in data.batches(heur, minibatch):
        mb, seq = data.minibatch(d, picked, device)
        need = torch.zeros(len(mb["kind"]), dtype=torch.bool, device=seq.device)
        need[seq[torch.arange(len(seq), device=seq.device), (seq >= 0).sum(1) - 1]] = True  # the last row of each
        pi = net({k: mb[k] for k in INPUTS}, seq=seq, need=need)["pi"]
        action = mb["own_action"].long().clamp(0, ACTIONS - 1)
        logp[torch.from_numpy(np.concatenate(picked))] = decide.safe_log(pi).gather(1, action[:, None])[:, 0].cpu()
    last_t, true_t = torch.as_tensor(last), torch.as_tensor(true)
    new, old = logp[last_t], d["logp"][true_t]
    ok = torch.isfinite(new)
    w = torch.where(ok, (new - old).exp().clamp(max=weight_max), torch.zeros_like(new))
    d["logp"][last_t] = torch.where(ok, new, torch.zeros_like(new))
    d["advantage"][last_t], d["target"][last_t] = d["advantage"][true_t], d["target"][true_t]
    d["valid"][last_t], d["pg_weight"][last_t] = 1.0, w
    out.update(heuristic_weight=float(w.mean()), heuristic_weight_zero=float((w < 0.05).float().mean()))
    return out


def update(net: Net, optimizer: torch.optim.Optimizer, d: dict, cfg: LeagueConfig, device, generator: torch.Generator | None = None) -> dict:
    """`cfg.epochs` passes of PPO over the rows marked valid, whole sequences per batch. -> means of the logged scalars."""
    used = (d["valid"] > 0).numpy()
    seqs = [rows for rows in d["sequences"] if used[rows].any()]
    if cfg.normalise_advantage and used.sum() > 1:
        a = d["advantage"][torch.from_numpy(used)]
        d["advantage"] = (d["advantage"] - a.mean()) / a.std().clamp_min(1e-6)
    total: dict = {}
    count = skipped = 0
    for _ in range(cfg.epochs):
        for picked in data.batches(seqs, cfg.minibatch, generator):
            mb, seq = data.minibatch(d, picked, device, EXTRA)
            stats = train.step(net, optimizer, mb, seq, cfg.loss, cfg.max_grad_norm)
            if stats["skipped"]:
                skipped += 1
                continue
            for k, v in stats.items():
                total[k] = total.get(k, 0.0) + v
            count += 1
    out = {k: v / max(count, 1) for k, v in total.items()}
    out.update(optimizer_steps=count, skipped=skipped)
    return out


def evaluate_now(net: Net, cfg: LeagueConfig, device) -> dict:
    """Greedy play against each evaluation opponent with true and with heuristic builds; the same seed every time."""
    out = {}
    for opponent in cfg.eval_opponents or cg.BUILTIN_PLAYERS:
        for fill in ("true", "heuristic"):
            r = evaluate.play(net, opponent, cfg.eval_games, fill, device, seed=cfg.seed + 1, threads=cfg.threads, time_limit_s=cfg.eval_time_limit)
            out[f"{opponent}/{fill}"] = {k: r[k] for k in ("win_rate", "margin", "games", "seconds", "mean_turns")}
    return out


def rate_at(cfg: LeagueConfig, it: int) -> float:
    """The learning rate of iteration `it`."""
    if it <= cfg.lr_warmup_iterations:
        return cfg.lr_warmup_start + (cfg.lr - cfg.lr_warmup_start) * (it - 1) / max(cfg.lr_warmup_iterations - 1, 1)
    if cfg.lr_end <= 0 or it <= cfg.lr_decay_start:
        return cfg.lr
    done = min((it - cfg.lr_decay_start) / max(cfg.lr_decay_iterations, 1), 1.0)
    return cfg.lr + (cfg.lr_end - cfg.lr) * done


def _by_kind(finished: dict) -> dict:
    """Copies played out, by who finished them: the snapshots counted together."""
    out: dict = {}
    for name, k in finished.items():
        key = "match:snapshots" if name.startswith("match:snap-") else name
        out[key] = out.get(key, 0) + k
    return out


def _fresh(path: Path) -> Path:
    """`path`, or `path-r1`, `path-r2`...: an earlier attempt's files are never written over."""
    out, k = path, 0
    while out.exists():
        k += 1
        out = path.with_name(f"{path.name}-r{k}")
    return out


def run(net: Net, cfg: LeagueConfig, out_dir: Path | str, data_dir: Path | str, device, log=print, resume: bool = False,
        base: int = 0, origin: str = "") -> list[dict]:  # fmt: skip
    """Iterations of collect and update from `net`; writes metrics.jsonl, last.pt, league.json, snapshots and
    evaluated checkpoints. `base`: iterations already behind `net` (checkpoints record base + iteration); `origin`:
    where `net` came from. Both are kept in config.json."""
    out_dir, data_dir = Path(out_dir), Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    optimizer = train.optimizer_for(net, cfg)
    full = [g["lr"] for g in optimizer.param_groups]  # each group's rate before any decay
    mix = torch.Generator().manual_seed(cfg.seed)
    league = League(cfg, out_dir)
    start, history = 0, []

    def write(line: dict) -> None:
        history.append(line)
        with open(out_dir / "metrics.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(line) + "\n")

    def show(ev: dict) -> str:
        return " | ".join(f"{k} {v['win_rate']:.3f}" for k, v in ev.items())

    if resume and (out_dir / "league.json").exists():
        state = json.loads((out_dir / "league.json").read_text(encoding="utf-8"))
        ck = torch.load(out_dir / "last.pt", map_location=device, weights_only=False)
        net.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        league.restore(state, device)
        league.load_fixed(device)
        start = int(state["iteration"])
        log(f"resumed after iteration {start}: snapshots {list(league.nets)}")
    else:
        (out_dir / "config.json").write_text(json.dumps({"league": asdict(cfg), "model": net.describe(), "start": origin, "base": base}, indent=1), encoding="utf-8")
        league.load_fixed(device)
        league.add(net, "snap-00000")
        if cfg.eval_every:
            ev = evaluate_now(net, cfg, device)
            write({"iteration": 0, "eval": ev})
            log(f"iteration 0: {show(ev)}")
    t_run = time.perf_counter()
    pool = workers.Collectors(cfg.collectors, device) if cfg.collectors > 1 else None
    try:
        return _iterations(net, cfg, out_dir, data_dir, device, log, optimizer, mix, league, start, history, write, show, t_run, pool, full, base)
    finally:
        if pool is not None:
            pool.close()


def _iterations(net, cfg, out_dir, data_dir, device, log, optimizer, mix, league, start, history, write, show, t_run, pool, full, base) -> list[dict]:
    weights = team_weights(cfg)
    clone_net, file_index, team_count, picker = None, None, 0, None
    if cfg.clone:
        clone_net = train.load(cfg.clone, device)[0].eval().requires_grad_(False)
    if cfg.agent_teams > 0 or cfg.team_focus > 0:
        probe = cg.BatchEnv(teams_file(cfg), 2, seed=1, threads=1)
        file_index = np.asarray(probe.team_file_index).astype(np.int64)
        team_count = int(probe.team_file_count)
        del probe
    if cfg.picker:
        picker = tuple(x.strip() for x in cfg.picker.split(",")) if "," in cfg.picker else cfg.picker
    for it in range(start + 1, cfg.iterations + 1):
        extra = {"iteration": it, "trained_iterations": base + it, "league": asdict(cfg)}
        t0 = time.perf_counter()
        for group, rate in zip(optimizer.param_groups, full, strict=True):
            group["lr"] = rate * rate_at(cfg, it) / cfg.lr
        players = league.players()
        own_w, other_w = league.team_weights(team_count, weights) or (None, weights)
        ccfg = collect.CollectConfig(games=cfg.games, envs=cfg.envs, seed=cfg.seed * 100000 + it, threads=cfg.threads, players=players,
                                     learner=LEARNER, branch_per_game=cfg.branch_per_game, finishers=cfg.finishers, copy_slots=cfg.copy_slots,
                                     heuristic_per_seat=cfg.heuristic_per_seat, teams=teams_file(cfg), team_weights=other_w,
                                     agent_weights=own_w, picker=picker, clone=CLONE if clone_net is not None else "",
                                     clone_sharpen=cfg.clone_sharpen, balanced_seats=own_w is not None and cfg.agent_teams <= 0)  # fmt: skip
        where = _fresh(data_dir / f"iter-{it:05d}")
        others = {**league.nets, **league.fixed, **({CLONE: clone_net} if clone_net is not None else {})}
        if pool is None:
            info = collect.collect(ccfg, where, net, device, log=lambda *_: None, nets=others)
        else:  # the collectors read the networks from their files
            workers._release(device)
            train.save(out_dir / "learner.pt", net, None, {"before_iteration": it})
            files = {LEARNER: out_dir / "learner.pt", **{n: out_dir / f"snapshot-{n}.pt" for n in league.nets},
                     **{n: Path(p).resolve() for n, p in cfg.fixed}}  # fmt: skip
            if clone_net is not None:
                files[CLONE] = Path(cfg.clone).resolve()
            info = pool.collect(ccfg, where, files)
        t1 = time.perf_counter()
        d = data.load(sorted(where.glob("**/shard-*.npz")), gamma=cfg.gamma)
        learner = d["players"].index(LEARNER)
        results = league.record(d, learner, file_index)
        line = {"iteration": it, "data": where.name, "games": info["games"], "rows": info["rows"], "mb": info["mb"], "lr": rate_at(cfg, it)}
        line.update(returns(d, learner, cfg.gamma, cfg.lam))
        line.update(heuristic_rows(net, d, learner, cfg.weight_max, device))
        t2 = time.perf_counter()
        line.update(update(net, optimizer, d, cfg, device, mix))
        t3 = time.perf_counter()
        line["results"] = {n: [round(s, 1), g] for n, (s, g) in results.items()}
        line["shares"] = {n: round(w, 3) for n, w in players}
        if file_index is not None:
            line["teams"] = league.team_summary()
        line["copies"] = {k: info["copies"][k] for k in ("roots", "pairs", "played", "void", "seconds")} if "copies" in info else {}
        if info.get("copies", {}).get("finished"):
            line["copies"]["finished"] = _by_kind(info["copies"]["finished"])
        line["collect_stats"] = info["stats"]
        if it % cfg.snapshot_every == 0:
            gone = league.add(net, f"snap-{it:05d}")
            line["snapshot"] = {"added": f"snap-{it:05d}", "dropped": gone}
        train.save(out_dir / "last.pt", net, optimizer, extra)
        (out_dir / "league.json").write_text(json.dumps({"iteration": it, **league.state()}), encoding="utf-8")
        if cfg.eval_every and it % cfg.eval_every == 0:
            train.save(out_dir / f"iter-{it:05d}.pt", net, None, extra)
            line["eval"] = evaluate_now(net, cfg, device)
        t4 = time.perf_counter()
        line.update(collect_s=round(t1 - t0, 1), load_s=round(t2 - t1, 1), update_s=round(t3 - t2, 1), eval_s=round(t4 - t3, 1),
                    total_s=round(t4 - t_run, 1))  # fmt: skip
        write(line)
        snaps = [(s, g) for n, (s, g) in results.items() if n in league.records and n.startswith("snap-")]
        won = {n: round(s / g, 2) for n, (s, g) in results.items() if not n.startswith("snap-")}
        won["snapshots"] = round(sum(s for s, _ in snaps) / max(sum(g for _, g in snaps), 1), 2)
        log(f"iteration {it}: {info['games']} games {line['collect_s']} s, {line['true_rows']} + {line['heuristic_rows']} rows, "
            f"update {line['update_s']} s ({line['optimizer_steps']} steps) | won {won} | kl {line.get('approx_kl', 0):.4f} "
            f"clip {line.get('clip_frac', 0):.3f} entropy {line.get('entropy', 0):.3f} value {line.get('value', 0):.3f} "
            f"explained {line['explained']:.2f} tau {line.get('tau', 0):.4f} skipped {line['skipped']}")  # fmt: skip
        if "teams" in line:
            t = line["teams"]
            log(f"iteration {it} teams: {t['teams_judged']} judged of {t['teams_met']} met, mean {t['mean']}, lowest {t['lowest']}, "
                f"{t['below_half']} below 50%, {t['below_60']} below 60%; worst {t['worst'][:5]}")  # fmt: skip
        if "eval" in line:
            log(f"iteration {it} evaluation ({line['eval_s']} s): {show(line['eval'])}")
    return history

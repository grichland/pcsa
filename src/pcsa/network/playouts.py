"""Our action by whole games played out (cg.playouts): a player around lookahead with a scorer.

Lookahead answers first; its worlds (their three and builds, their odds for this turn) are then each made an engine
game and played to the end, the scorer's network choosing for both sides. Every action meets the same worlds, replies
and luck. All open actions get `first` playouts, the best `keep` of them `then` more, and the best mean result is
played. Replacements and team preview stay lookahead's. Whatever goes wrong, lookahead's action stands.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import champions_gym as cg
import numpy as np
import torch

from pcsa.common.clock import precise_now
from pcsa.network.scorer.contract import INPUTS
from pcsa.network.scorer.model import Cache, inputs

IDS = Path(__file__).resolve().parents[3] / "assets" / "sets" / "cg_ids.json"  # CG's data/ids.json: name -> number
KIND_TURN = 1
US, THEM = 0, 1
TINY = 1e-9  # odds below this are none
CHOICE = 2  # actions that make a choice
MEGA, SWITCH = 4, 8  # an action: move 0-3, with Mega 4-7, switch to team slot 8-10
BUILD = ("moves", "item", "ability", "nature", "points")


@dataclass(frozen=True)
class Options:
    """cg.playouts: playouts an action in the first and second round, actions kept for the second, turns a playout
    may last (then the network's value), and the time for both rounds (unfinished playouts take the value too)."""

    first: int = 96
    then: int = 320
    keep: int = 3
    turns: int = 40
    ms: int = 9000


@dataclass
class World:
    game: Any
    three: list[dict]  # lead first, as the game was built
    weight: float
    shown: list[bool]
    replies: list[int]  # their actions this turn
    odds: np.ndarray


class Ids:
    """CG's names as the numbers of the observation (obs/src/vocab.rs)."""

    def __init__(self, path: Path = IDS) -> None:
        names = json.loads(path.read_text(encoding="utf-8"))
        self.moves, self.items, self.abilities = names["moves"], names["items"], names["abilities"]
        self.natures = {name: i for i, name in enumerate(cg.NATURES)}
        found = (len(names["species"]) + 1, len(self.moves), len(self.items) + 1, len(self.abilities))
        wanted = tuple(cg.VOCAB[k] for k in ("species", "moves", "items", "abilities"))
        if found != wanted:
            raise ValueError(f"{path} has {found} names, Champions Gym {wanted}: copy its data/ids.json again")

    def sets(self, worlds: list[World]) -> dict[str, np.ndarray]:
        """Their three of every world as the arrays of CG's OppSets [worlds, 3, ...], in the game's team order."""
        n = len(worlds)
        out = {
            "slot": np.zeros((n, 3), np.int8), "moves": np.zeros((n, 3, 4), np.int32),
            "item": np.zeros((n, 3), np.int32), "ability": np.zeros((n, 3), np.int32),
            "nature": np.zeros((n, 3), np.uint8), "points": np.zeros((n, 3, 6), np.uint8),
        }  # fmt: skip
        for w, world in enumerate(worlds):
            for i, mon in enumerate(world.three):
                moves = [self.moves.get(m, 0) for m in mon["moves"]][:4]
                out["slot"][w, i], out["moves"][w, i, : len(moves)] = mon["slot"], moves
                out["item"][w, i] = self.items.get(mon["item"], -1) + 1 if mon.get("item") else 1
                out["ability"][w, i] = self.abilities.get(mon.get("ability") or "", 0)
                out["nature"][w, i] = self.natures.get(mon.get("nature") or "serious", self.natures["serious"])
                out["points"][w, i] = mon.get("points") or [0] * 6
        return out


def world_of(battle: Any, found: dict) -> World | None:
    """One of lookahead's worlds (notes.search.worlds) as a game at this request; None without a legal reply."""
    if not found.get("odds"):
        return None
    preview, names = list(battle.opponent_preview), [m["mon"] for m in found["three"]]
    three = [{"slot": preview.index(m["mon"]), **{k: m[k] for k in BUILD}} for m in found["three"]]
    game, _ = cg.game_from_battle(battle, three)
    active, legal = int(game.readout().active[THEM]), game.masks()[THEM]
    replies = []
    for x in found["theirs"]:
        if x["kind"] == "switch":
            replies.append(SWITCH + names.index(x["mon"]))
        else:
            moves = three[active]["moves"]
            replies.append((moves.index(x["move"]) if x["move"] in moves else 0) + (MEGA if x.get("mega") else 0))
    odds = np.array(found["odds"], float) * np.array([float(legal[r]) for r in replies])
    if not odds.sum() > 0:
        return None
    shown = [bool(m["shown"]) for m in found["three"]]
    return World(game, three, float(found["weight"]), shown, replies, odds / odds.sum())


class Playouts:
    """Games played on from their positions, every side choosing by the network: ours its best action, theirs drawn
    from its odds for them."""

    def __init__(self, net: Any, options: Options, threads: int = 4, seed: int = 0) -> None:
        self.net, self.options, self.threads = net, options, threads
        self.ids, self.rng = Ids(), np.random.default_rng(seed)

    @torch.no_grad()
    def play(self, games: list, world: np.ndarray, sets: dict[str, np.ndarray], seen: np.ndarray,
             starts: tuple[np.ndarray, np.ndarray], until: float) -> np.ndarray:  # fmt: skip
        """Each game's result (1 won, -1 lost; the network's value when cut off): game i of world `world[i]` starts
        with the actions `starts[0][i]` (ours) and `starts[1][i]`; `seen`
        [n, 3]: which of their three have been on the field."""
        ours, theirs = starts
        n = len(games)
        result, live, cache = np.zeros(n), np.arange(n), Cache(self.net, n)
        began, seen, first = np.array([g.turn for g in games]), seen.copy(), True
        while True:
            for i in live:
                if games[i].ended:
                    result[i] = {US: 1.0, THEM: -1.0}.get(games[i].winner, 0.0)
            live = np.array([i for i in live if not games[i].ended], dtype=np.int64)
            if not len(live):
                return result
            now = [games[i] for i in live]
            kinds, masks = np.array([g.kinds() for g in now]), np.stack([g.masks() for g in now]).astype(bool)
            active = np.array([int(g.readout().active[THEM]) for g in now])
            seen[live[active >= 0], active[active >= 0]] = True
            active = active.clip(0)
            rows = self._rows(sets["slot"][world[live]].astype(int), seen[live], active)
            picked = {k: v[world[live][:, None], rows] for k, v in sets.items()}
            obs = cg.game_tensors(now, [US] * len(now), opp_sets=cg.OppSets(**picked), threads=self.threads)
            policy, odds, value = self._ask(obs, live, kinds[:, US] > 0, cache)
            stop = precise_now() >= until
            cut = np.array([g.turn for g in now]) - began[live] >= self.options.turns
            cut |= stop and not first
            result[live[cut]] = value[cut].clip(-1.0, 1.0)
            for j in np.flatnonzero(~cut):
                i, a, b = live[j], None, None
                if kinds[j, US] > 0:
                    a = int(ours[i]) if first else int(np.where(masks[j, US], policy[j] + TINY, 0.0).argmax())
                if kinds[j, THEM] > 0:
                    legal = np.flatnonzero(masks[j, THEM])
                    if first:
                        b = int(theirs[i])
                    else:
                        slots, moves = obs.row_ids[j, 3, 3:7], sets["moves"][world[i], active[j]]
                        b = self._reply(legal, odds[j], slots, moves, rows[j])
                games[i].step(a, b)
            live, first = live[~cut], False

    @staticmethod
    def _rows(slots: np.ndarray, seen: np.ndarray, active: np.ndarray) -> np.ndarray:
        """Their team slots by token row (CG's truth order): the active, the others seen, the unseen; each in
        preview order."""
        key = np.where(seen, 0, 10) + slots
        key[np.arange(len(key)), active] = -1
        return np.argsort(key, axis=1, kind="stable")

    def _ask(self, obs: Any, live: np.ndarray, asked: np.ndarray, cache: Cache) -> tuple[np.ndarray, ...]:
        """(our policy [n, 14], their odds [n, 14], the value [n]); a turn without a request of ours leaves no
        history, as in a real game."""
        batch, n = inputs({k: getattr(obs, k) for k in INPUTS}), len(live)
        policy, odds, value = np.zeros((n, 14), np.float32), np.zeros((n, 14), np.float32), np.zeros(n, np.float32)
        for mine, at in ((True, np.flatnonzero(asked)), (False, np.flatnonzero(~asked))):
            if not len(at):
                continue
            part = {k: v[torch.from_numpy(at)] for k, v in batch.items()}
            kept = {"memory": cache, "slots": torch.from_numpy(live[at])} if mine else {}
            out = self.net(part, **kept)
            policy[at], odds[at], value[at] = out["pi"].numpy(), out["p_opp"].numpy(), out["value"].numpy()
        return policy, odds, value

    def _reply(self, legal: np.ndarray, odds: np.ndarray, slots: np.ndarray, moves: np.ndarray,
               rows: np.ndarray) -> int:  # fmt: skip
        """One of their `legal` actions drawn by the network's odds (even when it gives none of them any)."""
        if len(legal) == 1:
            return int(legal[0])
        p = np.zeros(len(legal))
        for c, action in enumerate(legal):
            if action >= SWITCH:
                p[c] = odds[SWITCH + int(np.flatnonzero(rows == action - SWITCH)[0])]
            elif len(at := np.flatnonzero(slots == moves[action % MEGA])):
                p[c] = odds[at[0] + (MEGA if action >= MEGA else 0)]
        p = p / p.sum() if p.sum() > TINY else np.full(len(legal), 1 / len(legal))
        return int(self.rng.choice(legal, p=p))

    def choose(self, worlds: list[World], actions: list[int]) -> tuple[int, dict]:
        """(the best action, what was found): two rounds over the same worlds, replies and luck for every action."""
        o, began = self.options, precise_now()
        until, sets = began + o.ms / 1000.0, self.ids.sets(worlds)
        share = np.cumsum([w.weight for w in worlds])
        share, left = share / share[-1], list(actions)
        results: dict[int, list[np.ndarray]] = {a: [] for a in actions}
        for count in (o.first, o.then):
            if not count or len(left) < CHOICE or (results[left[0]] and precise_now() >= until):
                break
            draws = (np.arange(count) + self.rng.random()) / count
            world = np.searchsorted(share, draws).clip(0, len(worlds) - 1)
            theirs = [int(self.rng.choice(worlds[w].replies, p=worlds[w].odds)) for w in world]
            luck = self.rng.integers(1 << 40, size=count)
            games = [worlds[w].game.fork(int(z)) for _ in left for w, z in zip(world, luck, strict=True)]
            seen = np.array([worlds[w].shown for w in world] * len(left), bool)
            starts = np.repeat(left, count), np.tile(theirs, len(left))
            found = self.play(games, np.tile(world, len(left)), sets, seen, starts, until)
            found = found.reshape(len(left), count)
            for action, row in zip(left, found, strict=True):
                results[action].append(row)
            left = sorted(left, key=lambda a: -float(np.concatenate(results[a]).mean()))[: max(o.keep, 1)]
        pooled = {a: np.concatenate(r) for a, r in results.items() if r}
        notes = {
            "values": {str(a): round(float(r.mean()), 4) for a, r in pooled.items()},
            "played": {str(a): len(r) for a, r in pooled.items()},
            "ms": round(1000 * (precise_now() - began), 1),
        }
        return left[0], notes


class PlayoutPlayer:
    """CG's lookahead player with our turns chosen by playouts; its other answers and hooks are lookahead's own."""

    def __init__(self, player: Any, options: dict | None = None, seed: int = 0) -> None:
        self.player, self.name = player, player.name
        scorer = player.scorer
        self.playouts = Playouts(scorer.net, Options(**(options or {})), max(1, torch.get_num_threads()), seed)
        self.last: dict | None = None
        self.counts = {"turns": 0, "changed": 0, "failed": 0}
        self.last_error: str | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.player, name)

    def teampreview(self, battle: Any) -> Any:
        self.last = None
        return self.player.teampreview(battle)

    def choose_move(self, battle: Any) -> int:
        self.last = None
        action = int(self.player.choose_move(battle))
        if battle.kind != KIND_TURN:
            return action
        try:
            found = self._playouts(battle, action)
        except Exception as error:  # lookahead's answer stands
            self.counts["failed"] += 1
            self.last_error = f"{type(error).__name__}: {error}"
            self.last = {"error": self.last_error}
            return action
        return action if found is None else found

    def _playouts(self, battle: Any, action: int) -> int | None:
        search = self.player.search_notes() or {}
        closed = {c.get("action") for c in search.get("closed") or []}
        mask = battle.mask
        actions = [a["action"] for a in search.get("actions") or []
                   if a["action"] not in closed and a.get("score") is not None and mask[a["action"]]]  # fmt: skip
        worlds = [w for w in (world_of(battle, w) for w in search.get("worlds") or []) if w is not None]
        if len(actions) < CHOICE or not worlds:
            return None
        with self.player.scorer.lock:  # one pass of the network at a time
            best, notes = self.playouts.choose(worlds, actions)
        self.counts["turns"] += 1
        self.counts["changed"] += best != action
        self.last = {**notes, "lookahead": action, "chosen": best}
        return best

    def search_notes(self) -> dict | None:
        """Lookahead's notes with `playouts`; `chosen` is the action played."""
        notes = self.player.search_notes()
        if notes is not None and self.last is not None:
            notes["playouts"] = self.last
            if "chosen" in self.last:
                notes["chosen"] = self.last["chosen"]
        return notes

    def status(self) -> dict:
        return {**self.player.status(), "playouts": {**self.counts, "last_error": self.last_error}}

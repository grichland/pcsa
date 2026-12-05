"""The network as a `champions_gym.neural` policy, for `champions_gym.neural.evaluate` and a live Session:

    player: "champions_gym.neural:load"
    player_args: {policy: "trainer.policy:Stage2Policy", checkpoint: "runs/.../last.pt", device: "cpu"}

The network reads observations filled with a build of the opponent. `builds="heuristic"` (live): the build is
guessed from the player's view (builds.py) and each decision is observed again through
`champions_gym.tensors(battle, opp_sets=...)`. The memory holds what earlier decisions computed while reading the
opponent's rows, so the policy keeps each earlier decision's Battle and the guess the memory was computed with;
when the guess changes, the earlier decisions are observed again with the new guess and passed through the
network again before the current one. `builds="given"`: the arrays are used as they come (a caller that already
filled them, e.g. with the truth).

It returns log(pi) over the 14 actions: the shell's argmax is the greedy action, sampling at temperature 1 the
training policy. One lock per policy object around every call.
"""

from __future__ import annotations

import os
import threading
from collections import Counter
from typing import Any, Sequence

import numpy as np
import torch

import champions_gym as cg
from trainer import builds as heuristic
from pcsa.network.scorer import contract, model
from trainer import train
from pcsa.network.scorer.contract import INPUTS

ARRAYS = ("rows", "row_ids", "field", "last", "last_ids", "mask", "opp_prior", "opp_preview", "opp_preview_seen")


def _finite(x: torch.Tensor) -> list:
    return [float(v) if np.isfinite(v) else None for v in x.tolist()]


class Stage2Policy:
    def __init__(self, checkpoint: str | None = None, device: str = "cpu", threads: int = 4, builds: str = "heuristic",
                 net: model.Net | None = None, table: Any = None, requery_refused: bool = False, log_matrix: bool = False) -> None:  # fmt: skip
        if builds not in ("heuristic", "given"):
            raise ValueError("builds: 'heuristic' or 'given'")
        if device == "cpu":
            torch.set_num_threads(int(threads))
        if net is None:
            if checkpoint is None:
                raise ValueError("a checkpoint or a network is needed")
            net, _ = train.load(checkpoint, device)
        self.net, self.device, self.fill, self.log_matrix = net.to(device).eval(), device, builds, log_matrix
        self.lay = net.layout
        self.table = table if table is not None else (heuristic.BuildTable() if builds == "heuristic" else None)
        self.cache = model.Cache(net, 8, device)
        self.hist: dict[int, list] = {}  # slot -> [(Battle, View)]: the game's earlier decisions, as they were asked
        self.guess: dict[int, tuple] = {}  # slot -> the guess its memory was computed with
        self.lock = threading.Lock()
        self.counts: Counter = Counter()
        c = contract.cg_contract()
        self.info = {
            "contract": c["contract"], "layout_hash": self.lay.hash, "shapes": {k: list(c["shapes"][k]) for k in ARRAYS}, "vocab": c["vocab"],
            "model_id": os.path.abspath(checkpoint) if checkpoint else "untrained",
            "model_hash": train.file_hash(checkpoint) if checkpoint else None,
            "requery_refused": bool(requery_refused), "builds": builds, "window": net.cfg.window,
        }  # fmt: skip

    def reset(self, slots: Sequence[int]) -> None:
        with self.lock:
            self.cache.grow(max(slots, default=0) + 1)
            self.cache.reset(list(slots))
            for s in slots:
                self.hist.pop(s, None)
                self.guess.pop(s, None)

    def _observed(self, battle, guess, view) -> tuple[dict, int]:
        """One decision observed with a guess: (the network's input arrays, CG's fallback count)."""
        t, fallbacks = cg.tensors(battle, opp_sets=self.table.one(guess, view), return_fallbacks=True)
        return {k: np.asarray(getattr(t, k)) for k in INPUTS}, int(fallbacks)

    def _rebuild(self, slots: list[int], guesses: list) -> None:
        """The memory of these slots made again from scratch with their new guesses."""
        histories = []
        for s, guess in zip(slots, guesses, strict=True):
            rows = [self._observed(b, guess, v)[0] for b, v in self.hist[s]]
            histories.append({k: np.stack([r[k] for r in rows]) for k in INPUTS})
            self.guess[s] = guess
        self.counts["rebuilds"] += len(slots)
        self.counts["replayed"] += model.replay(self.net, self.cache, slots, histories, self.device)

    def _batch(self, arrays: Any, slots: Sequence[int], battles: Any) -> tuple[dict, list]:
        """The network's inputs for these decisions, their memories brought up to date first. -> (batch, extras)."""
        self.cache.grow(max(slots) + 1)
        if self.fill == "given":
            return model.inputs(arrays, self.device), [{} for _ in slots]
        vs = heuristic.views(arrays, self.lay)
        guesses = [self.table.guess(v) for v in vs]
        changed = [r for r, s in enumerate(slots) if self.hist.get(s) and self.guess.get(s) != guesses[r]]
        if changed:
            self._rebuild([slots[r] for r in changed], [guesses[r] for r in changed])
        rows, extras = [], []
        for r, s in enumerate(slots):
            row, fallbacks = self._observed(battles[r], guesses[r], vs[r])
            rows.append(row)
            extras.append({"rebuilt": len(self.hist.get(s, ())) if r in changed else 0, "fallbacks": fallbacks})
            self.hist.setdefault(s, []).append((battles[r], vs[r]))
            self.guess[s] = guesses[r]
            self.counts["fallbacks"] += fallbacks
        b = {k: torch.from_numpy(np.stack([row[k] for row in rows])).to(self.device) for k in INPUTS}
        return b, extras

    @torch.no_grad()
    def decide(self, arrays: Any, slots: Sequence[int], battles: Any = None) -> dict:
        with self.lock:
            slots = list(slots)
            b, extras = self._batch(arrays, slots, battles)
            out = self.net.forward(b, memory=self.cache, slots=torch.as_tensor(slots, dtype=torch.long, device=self.device))
            self.counts["decisions"] += len(slots)
        pi, opp, score, matrix = out["pi"].cpu(), out["opp_scores"].cpu(), out["score"].cpu(), out["matrix"].cpu()
        for r, e in enumerate(extras):
            e["opp_scores"], e["score"] = _finite(opp[r]), score[r].tolist()
            if self.log_matrix:
                e["matrix"] = matrix[r].tolist()
        scores = torch.where(pi > 0, pi.clamp_min(1e-38).log(), torch.full_like(pi, float("-inf")))
        return {"scores": scores, "value": out["value"].cpu(), "extras": extras}

    @torch.no_grad()
    def observe(self, arrays: Any, slots: Sequence[int], actions: Sequence[Any] = ()) -> None:
        """Requests answered without asking (a restart's replay). CG passes the player's-view arrays here but not
        the Battles, so with the heuristic build these decisions cannot be filled or kept for a later recompute:
        they stay out of the memory and are counted. With given builds the memory step is taken as usual."""
        with self.lock:
            slots = list(slots)
            if self.fill == "given":
                self.cache.grow(max(slots) + 1)
                self.net.forward(model.inputs(arrays, self.device), memory=self.cache, slots=torch.as_tensor(slots, dtype=torch.long, device=self.device))
            else:
                self.counts["observed_without_battle"] += len(slots)

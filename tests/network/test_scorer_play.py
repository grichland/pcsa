"""The lookahead scorer (pcsa.network.scorer) through Champions Gym's own binding: real lookahead games with the
scorer, every batch's roots, some leaves and every leaf after a between position checked against a fresh pass of the
network over the window the batch gives (the last 16 of its history entries, the root, the leaf's between positions
in order, the leaf); in a live Session, the scorer's notes in the reply and what a reply looks like when the scorer
fails (pcsa.cg.adapter.search_failure); in games, the notes of a single legal action. Champions Gym 0.9.0.dev4
and later have the scorer binding (champions_gym.scorer).

Uses the committed checkpoint assets/models/phase-b-w16-iter-00100.pt.
"""

from __future__ import annotations

import json
import os
from typing import Any

import champions_gym as cg
import champions_gym.scorer as cg_scorer
import numpy as np
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

from champions_gym.live import Session  # noqa: E402

from pcsa.cg import startup  # noqa: E402
from pcsa.cg.adapter import search_failure  # noqa: E402
from pcsa.cg.stream import Stream  # noqa: E402
from pcsa.common.config import load_config  # noqa: E402
from pcsa.common.paths import repo_root  # noqa: E402
from pcsa.network.scorer import Scorer, model  # noqa: E402
from pcsa.network.scorer import checkpoint as ckpt  # noqa: E402
from pcsa.network.scorer.contract import INPUTS  # noqa: E402
from pcsa.network.scorer.scorer import soft_clip  # noqa: E402
from tests import configs  # noqa: E402
from tests.cg.helpers import START, TAG, TURN1, request  # noqa: E402
from tests.network.test_scorer import POOL  # noqa: E402

CHECKPOINT = repo_root() / "assets" / "models" / "phase-b-w16-iter-00100.pt"
PLAYER = "lookahead@worlds=5,blend=0.8"
# cg.play_games steps a BatchEnv with replace_before_rows=False (rows first): between positions match it only with
# rowsfirst=1 (SCORER.md section 3); a live Session uses the default live order.
GAMES = PLAYER + ",rowsfirst=1"
TOL = 1e-4
LEAVES = 3  # leaves checked per world and call


class Recorder:
    """A scorer that hands every batch to the Scorer and keeps a copy of it and of the answer: the tuple of SCORER.md
    0.3 (Champions Gym 0.9.0.dev4) or the dict of 0.4 (0.9.0.dev5, its `ours` kept too), returned as it came."""

    def __init__(self, scorer: Scorer) -> None:
        self.scorer, self.scale, self.info, self.history = scorer, scorer.scale, scorer.info, scorer.history
        self.calls: list[dict[str, Any]] = []

    def score(self, b: Any) -> Any:
        answer = self.scorer.score(b)
        dict_answer = isinstance(answer, dict)
        values, odds, notes = (answer["values"], answer["odds"], answer["notes"]) if dict_answer else answer
        self.calls.append({
            "positions": {k: np.array(getattr(b, k)) for k in ("world", "root", "root_index", "history", "after", "prev")},
            "between": np.array(b.between).astype(bool),
            "obs": {k: np.array(getattr(b.obs, k)) for k in INPUTS}, "values": values.copy(), "odds": odds.copy(),
            "notes": notes, "ours": answer["ours"].copy() if dict_answer else None,
            "preview": bool(getattr(b, "preview", False)),
        })  # fmt: skip
        return answer


def fresh(net: model.Net, obs: dict[str, np.ndarray], windows: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    """The values (held to the scale) and opponent odds [W, 14] of the last position of each window (rows into
    `obs`) after a fresh pass over it; windows of one length go through the network together."""
    values, odds = np.zeros(len(windows)), np.zeros((len(windows), 14))
    for length in sorted({len(w) for w in windows}):
        at = [i for i, w in enumerate(windows) if len(w) == length]
        rows = np.asarray([windows[i] for i in at]).reshape(-1)
        seq = torch.arange(len(rows)).view(len(at), length)
        with torch.no_grad():
            out = net(model.inputs({k: obs[k][rows] for k in INPUTS}), seq=seq)
        values[at] = soft_clip(out["value"].numpy()[seq[:, -1]].astype(np.float64), -1.0, 1.0)
        odds[at] = out["opp_scores"].exp().numpy()[seq[:, -1]]
    return values, odds


def chain(prev: np.ndarray, row: int) -> list[int]:
    """The between positions of a leaf's line, oldest first, from the batch's `prev`."""
    out: list[int] = []
    at = int(prev[row])
    while at >= 0:
        out.insert(0, at)
        at = int(prev[at])
    return out


def network() -> model.Net:
    return ckpt.load(CHECKPOINT)[0].eval()


def test_lookahead_games_with_the_scorer_match_a_fresh_pass(tmp_path) -> None:
    """Every root, the first leaves of each world and every leaf after a between position equal a fresh pass over
    its window, also with 15 history entries, where each between position pushes an older one out."""
    net = network()
    rec = Recorder(Scorer(net=net, threads=2))
    player = cg_scorer.ScorerPlayer(GAMES, scorer=rec)
    # CG 0.9.0.dev11's 874 plain pool teams, pinned: each release's pool changes the games a seed draws. Seed 5:
    # on dev13 seed 2's games no longer chained leaves after a between position with a full history
    pool = [t for t in json.loads(POOL.read_text(encoding="utf-8")) if isinstance(t, list)]
    teams = tmp_path / "teams.json"
    teams.write_text(json.dumps(pool), encoding="utf-8")
    cg.play_games(player, "pilot_stall", 6, teams=str(teams), seed=5, batch=6)  # games past 16 requests of ours
    assert player.errors == [] and len(rec.calls) > 10
    longest, checked, chained, full = 0, 0, 0, 0
    for call in rec.calls:
        if call["preview"]:  # team preview (CG 0.9.0.dev7): first-decision values, odds not read
            continue
        p, obs = call["positions"], call["obs"]
        entry, root, between = p["history"].astype(bool), p["root"].astype(bool), call["between"]
        leaf = ~root & ~entry & ~between
        rows, windows = [], []
        for w in np.unique(p["world"]).tolist():
            earlier = np.flatnonzero(entry & (p["world"] == w)).tolist()[-15:]
            r = int(np.flatnonzero(root & (p["world"] == w))[0])
            leaves = np.flatnonzero(leaf & (p["world"] == w))
            picked = sorted(set(leaves[:LEAVES].tolist()) | set(leaves[p["prev"][leaves] >= 0].tolist()))
            longest = max(longest, len(earlier))
            rows.append(r)
            windows.append(earlier + [r])
            for row in picked:
                rows.append(row)
                windows.append((earlier + [r] + chain(p["prev"], row) + [row])[-16:])
                chained += p["prev"][row] >= 0
                full += p["prev"][row] >= 0 and len(earlier) == 15
        values, odds = fresh(net, obs, windows)
        assert np.abs(call["values"][rows] - values).max() < TOL
        at_roots = root[rows]
        assert np.abs(call["odds"][rows][at_roots] - odds[at_roots]).max() < TOL
        if call["ours"] is None:  # 0.3: their odds at the roots only
            assert not call["odds"][rows][~at_roots].any()
        else:  # 0.4: at the leaves too
            assert np.abs(call["odds"][rows] - odds).max() < TOL
        checked += len(rows)
        assert not call["values"][entry].any() and not call["odds"][entry].any()
        assert not call["values"][between].any() and not call["odds"][between].any()  # our replace requests in lines
        assert call["notes"]["leaves"] == int(leaf.sum())  # the notes given with each answer
        assert call["notes"]["between"] == int(between.sum())
    assert longest == 15 and checked > 100  # games past the window: CG sends 15 earlier requests
    assert chained > 200 and full > 20  # leaves after between positions, some with a full history
    assert not rec.scorer.memory.store  # CG sends the history: the scorer's own store is not used


class Failing:
    """A scorer whose call raises."""

    scale, history = (-1.0, 1.0), 0

    def score(self, b: Any) -> tuple:
        raise RuntimeError("the scorer failed on purpose")


def first_turn(scorer: Any) -> tuple[dict, Any]:
    """A live Session's reply to the first turn request of a battle (six legal actions) and its player."""
    session = Session(player="lookahead@worlds=3", player_args={"scorer": scorer})
    stream = Stream(TAG)
    for message in stream.preview(START, None):
        session.handle(message)
    r0 = request(0, TURN1)
    reply = [session.handle(message) for message in stream.decision(r0, r0.live)][-1]
    assert reply is not None and isinstance(reply.get("order"), dict)
    return reply, session._player


def test_a_live_reply_carries_the_scorers_notes() -> None:
    rec = Recorder(Scorer(net=network(), threads=2))
    reply, player = first_turn(rec)
    notes = reply["notes"]
    turn_calls = [c for c in rec.calls if not c["preview"]]  # CG 0.9.0.dev7 also asks the scorer at team preview
    assert len(notes["legal"]) > 1 and len(turn_calls) == 1 and player.errors == []
    assert notes["search"]["scorer"]["notes"] == turn_calls[0]["notes"]
    assert search_failure(notes) is None


def test_a_failed_search_is_answered_by_max_damage_and_seen_by_pcsa() -> None:
    """CG answers with max damage; the reply's notes.search says `answered_by: fallback` with the error in
    `reason`; the error is in the player's `errors`, its counts and its status (SCORER.md section 9)."""
    reply, player = first_turn(Failing())
    notes, cause = reply["notes"], "scorer: RuntimeError: the scorer failed on purpose"
    assert player.errors == [f"preview: {cause}", cause] and player.error_count == 2  # the preview failed first
    counts = player.counts()
    assert counts["scorer_errors"] == 1 and counts["fallback"] == 1
    assert counts["preview_fallback"] == 1 and counts["scorer_preview_errors"] == 1  # CG 0.9.0.dev7
    status = player.status()
    assert status["scorer_errors"] == 1 and status["fallback"] == 1 and status["last_error"] == cause
    assert notes["anomalies"] == 0  # not counted as an anomaly
    assert notes["search"] == {"answered_by": "fallback", "reason": cause}  # only who answered, and why
    assert search_failure(notes) == f"answered_by fallback: {cause}"


class Noting(cg_scorer.ScorerPlayer):
    """A ScorerPlayer that keeps each decision's notes as a live reply carries them (kind, legal, search)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.notes: list[dict] = []

    def choose_move(self, battle: Any) -> int:
        action = super().choose_move(battle)
        legal = [int(a) for a in battle.legal_actions()]
        kind = cg.env.KIND_NAMES.get(int(battle.kind))
        self.notes.append({"kind": kind, "legal": legal, "search": self.search_notes()})
        return action


def test_a_single_legal_action_is_answered_without_a_search_and_not_seen_as_failed() -> None:
    """Real games through the binding: a request with one legal action says `answered_by: single`, a searched one
    `scorer`; pcsa reads neither as a failed search."""
    player = Noting(GAMES, scorer=Scorer(net=network(), threads=2))
    cg.play_games(player, "tower", 3, seed=11, batch=3)
    single = [n for n in player.notes if len(n["legal"]) == 1]
    assert single, "these games have a request with one legal action"
    assert all(n["search"] == {"answered_by": "single", "reason": None} for n in single)
    searched = [n for n in player.notes if len(n["legal"]) > 1]
    assert searched and all(n["search"]["answered_by"] == "scorer" for n in searched)
    assert all(search_failure(n) is None for n in player.notes)
    assert search_failure({**single[0], "legal": [*single[0]["legal"], 10]}) is None  # `single` decides


def test_the_scorer_loads_by_name() -> None:
    player = cg_scorer.ScorerPlayer(PLAYER, scorer="pcsa.network.scorer:Scorer",
                                    scorer_args={"checkpoint": str(CHECKPOINT), "device": "cpu", "threads": 2})  # fmt: skip
    assert isinstance(player.scorer, Scorer) and player.scorer.history == 15


def test_the_start_up_check_reads_a_real_status() -> None:
    """pcsa's start-up check (pcsa.cg.startup.status_problems) on a live Session's status answer with the scorer's
    player_status (SCORER.md 0.3 section 9), for the shipped config/agent.yaml player (its scorer on the CPU: tests
    hide the GPU); a wrong checkpoint is refused."""
    cfg = configs.on_cpu(startup.resolved(load_config(repo_root() / "config" / "agent.yaml", environ={}).agent.cg))
    reply = Session(**startup.session_args(cfg)).handle(dict(startup.STATUS))
    assert reply is not None
    found = reply["status"]["player_status"]
    assert {k: found[k] for k in ("scorer_errors", "fallback", "last_error")} == {
        "scorer_errors": 0, "fallback": 0, "last_error": None}  # fmt: skip
    assert found["scorer"] == "pcsa.network.scorer.scorer.Scorer" and found["history"] == 15
    assert startup.status_problems(reply, cfg) == []
    other = cfg.model_copy(update={"player_args": {**cfg.player_args, "scorer_args": {"checkpoint": "C:/x.pt"}}})
    assert startup.status_problems(reply, other) == [
        f"the scorer's model_id {found['info']['model_id']} is not the configured C:/x.pt"]  # fmt: skip

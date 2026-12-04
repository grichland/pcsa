"""The rank before a run's first battle when the run never passes a screen that shows it: a run started right after
another one tapped Continue Battling begins on matchmaking or team selection (run 20261204-172904-run began on team
selection 36 s after 20261204-171101-run tapped Continue Battling on an options screen showing Ultra Ball rank 4;
battle 1 logged own_rank_before: unknown). Only a rank the game showed is taken: the previous run's last read, after
its last battle, with no battle started since and the previous run active a few minutes ago at most."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

RANK_KEYS = ("tier", "rank", "placement", "rating")
CARRY_WITHIN_S = 300.0  # longer and a battle could have been played in between


def previous_run_rank(run_dir: Path, now: float | None = None) -> tuple[dict, Path] | None:
    """The rank the latest other run under the same folder read last, with that run's folder; None when it cannot
    be trusted to still be the rank now (a battle in progress there, no read after its last battle, too old)."""
    now = datetime.now().timestamp() if now is None else now
    others = [p for p in run_dir.parent.glob("*/state.json") if p.parent.resolve() != run_dir.resolve()]
    if not others:
        return None
    state_path = max(others, key=lambda p: p.stat().st_mtime)
    previous = state_path.parent
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        last_write = max(p.stat().st_mtime for p in (state_path, previous / "events.jsonl") if p.is_file())
        if state.get("pending_battle") is not None or now - last_write > CARRY_WITHIN_S:
            return None
        rank = _last_read(previous, state)
    except (OSError, ValueError, AttributeError, TypeError):
        return None
    if not isinstance(rank, dict) or all(rank.get(k) is None for k in RANK_KEYS):
        return None
    return {k: rank.get(k) for k in RANK_KEYS}, previous


def _last_read(previous: Path, state: dict) -> dict | None:
    """After a battle: that battle's rank_after (read on its rewards/options screens); before any: the latest read."""
    played = int(state.get("played") or 0)
    if played == 0:
        history = state.get("rank_history") or []
        return history[-1] if history else None
    battle = previous / f"battle-{played}" / "battle.json"
    return json.loads(battle.read_text(encoding="utf-8")).get("rank_after") if battle.is_file() else None

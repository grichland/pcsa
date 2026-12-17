"""Reading the opponent (cg.read_top_p): an action's worst case counts only their likeliest replies.

CG scores an action by blend x the odds-weighted mean + (1 - blend) x the worst value over all their replies, so a
reply they almost never make can decide ours. Here the worst case is taken over the likeliest replies that together
hold `read_top_p` of the odds. CG's own score of each action moves by the difference, so what its rules and deeper
turns made of it stays. Only an order CG scored can be chosen."""

from __future__ import annotations

import re

import numpy as np

BLEND = re.compile(r"[@,]blend=([\d.]+)")


def likeliest(odds: np.ndarray, top_p: float) -> np.ndarray:
    """The mask of the fewest likeliest replies that hold `top_p` of the odds."""
    order = np.argsort(-odds, kind="stable")
    held = np.cumsum(odds[order])
    mask = np.zeros(len(odds), bool)
    mask[order[: int(np.searchsorted(held, top_p * held[-1] - 1e-9)) + 1]] = True
    return mask


def raised(worlds: list[dict], actions: int, top_p: float, blend: float) -> np.ndarray | None:
    """How much each action's score rises when its worst case leaves their unlikely replies out; None: unreadable."""
    total, weights = np.zeros(actions), 0.0
    for world in worlds:
        if not world.get("matrix") or not world.get("odds"):
            continue
        values, odds = np.array(world["matrix"], float), np.array(world["odds"], float)
        if values.shape != (actions, len(odds)) or not odds.sum() > 0:
            return None
        known = np.where(np.isnan(values), np.inf, values)
        worst, likely = known.min(1), known[:, likeliest(odds, top_p)].min(1)
        both = np.isfinite(worst) & np.isfinite(likely)
        weight = float(world.get("weight", 1.0))
        total += weight * np.where(both, np.where(both, likely, 0) - np.where(both, worst, 0), 0.0)
        weights += weight
    return (1.0 - blend) * total / weights if weights > 0 else None


def searched(search: dict, actions: int) -> np.ndarray:
    """The mask of the actions CG searched to its full depth, the only ones it plays (a world's `kept` is None for
    an action cut after the first turn); all of them when nothing was cut, none closed by a rule."""
    mask = np.zeros(actions, bool)
    for world in search.get("worlds") or []:
        kept = world.get("kept")
        mask |= np.array([k is not None for k in kept]) if kept and len(kept) == actions else True
    if not mask.any():
        mask[:] = True
    return mask


def reread(reply: dict, top_p: float | None) -> dict:
    """CG's reply with the order the read chooses, and `read` in its notes when that is another; else the reply."""
    notes = reply.get("notes") or {}
    search, blend = notes.get("search") or {}, BLEND.search(str(notes.get("player") or ""))
    actions = search.get("actions") or []
    if top_p is None or notes.get("kind") != "turn" or blend is None or any(a.get("score") is None for a in actions):
        return reply
    scores = np.array([a["score"] for a in actions], float)
    if not len(scores) or actions[int(scores.argmax())].get("order") != reply.get("order"):
        return reply  # CG did not play its top score: a rule or a fallback chose
    rise = raised(search.get("worlds") or [], len(actions), top_p, float(blend[1]))
    if rise is None:
        return reply
    chosen = actions[int(np.where(searched(search, len(actions)), scores + rise, -np.inf).argmax())]
    if chosen["order"] == reply["order"]:
        return reply
    read = {"cg": reply["order"], "played": chosen["order"]}
    return {**reply, "order": chosen["order"], "notes": {**notes, "read": read}}

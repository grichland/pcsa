"""Our three at team preview, chosen again from CG's own preview search (cg.lead_odds, cg.avoid_leads,
cg.avoid_together).

Live results follow an option's average value over the opponent's worlds; its worst case and CG's playouts, which
decide CG's pick, showed no relation to them (1,220 battles, 16 Dec 2026). CG also spreads the opponent's lead almost
evenly over their six, so the worlds are weighed again by how often each species really led."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from pcsa.battle.ids import to_id
from pcsa.common.config import CGConfig

ROOT = Path(__file__).resolve().parents[3]
Picks = tuple[int, int, int]


@lru_cache(maxsize=4)
def strengths(path: str) -> dict[str, float]:
    """Species id -> its strength as a lead (tools/opp_leads.py): the odds over a team are their softmax."""
    file = Path(path)
    return json.loads((file if file.is_absolute() else ROOT / file).read_text(encoding="utf-8"))["strength"]


def world_weights(worlds: list[dict], strength: dict[str, float]) -> np.ndarray:
    """The worlds' weights with CG's share of each lead replaced by the lead's real odds."""
    weight = np.array([w.get("weight", 1.0) for w in worlds], float)
    leads = np.array([to_id(w["lead"]) for w in worlds])
    out = np.zeros(len(worlds))
    for lead in set(leads.tolist()):
        mine = leads == lead
        if weight[mine].sum() > 0:
            out[mine] = weight[mine] / weight[mine].sum() * np.exp(strength.get(lead, 0.0))
    return out / out.sum()


def repick(picks: Picks, reply: dict, cfg: CGConfig, opponent: tuple[str | None, ...] = ()) -> Picks:
    """The three to bring, lead first; CG's `picks` when nothing is configured or its notes hold no preview search.
    `opponent`: their six at team preview, for cg.bring_against."""
    search = (reply.get("notes") or {}).get("search") or {}
    options, worlds, matrix = (search.get(k) or [] for k in ("options", "worlds", "matrix"))
    if not options or any(not o.get("mons") or len(o.get("picks") or ()) != len(picks) for o in options):
        return picks
    allowed = [i for i, o in enumerate(options) if _allowed([to_id(m) for m in o["mons"]], cfg)]
    needed = required(cfg, opponent)
    held = {i: len(needed & {to_id(m) for m in options[i]["mons"]}) for i in allowed}
    most = max(held.values(), default=0)  # their six can ask for more than three of ours: the lineups holding most
    allowed = [i for i in allowed if held[i] == most]  # a species not on our team asks for nothing
    if cfg.lead_odds and allowed and len(matrix) == len(options) and worlds and all(w.get("lead") for w in worlds):
        values = np.array(matrix, float)
        if values.shape == (len(options), len(worlds)) and np.isfinite(values).all():
            score = values @ world_weights(worlds, strengths(cfg.lead_odds))
            return _picks(options[max(allowed, key=lambda i: score[i])])
    own = next((i for i, o in enumerate(options) if tuple(o["picks"]) == picks), None)
    if own is None or own in allowed:
        return picks
    scored = [i for i in allowed if options[i].get("score") is not None]
    same = [i for i in scored if set(options[i]["picks"]) == set(picks)]
    if not same and to_id(options[own]["mons"][0]) in cfg.avoid_leads:
        return picks  # only the lead is unwanted and CG scored no other order of these three
    best = same or scored
    return _picks(options[max(best, key=lambda i: options[i]["score"])]) if best else picks


def required(cfg: CGConfig, opponent: tuple[str | None, ...]) -> set[str]:
    """Our species that cg.bring_against asks for against any of their six (a form counts as its base species)."""
    theirs = {to_id(name) for name in opponent if name}
    return {
        to_id(ours)
        for species, bring in cfg.bring_against.items()
        if any(name.startswith(to_id(species)) for name in theirs)
        for ours in bring
    }


def _allowed(mons: list[str], cfg: CGConfig) -> bool:
    """Not led by an avoided species and holding no group of species that is not brought together."""
    return mons[0] not in cfg.avoid_leads and not any(set(group) <= set(mons) for group in cfg.avoid_together)


def _picks(option: dict) -> Picks:
    a, b, c = option["picks"]
    return a, b, c

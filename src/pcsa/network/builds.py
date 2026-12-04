"""Opposing builds and CG's species, nature and move tables (assets/game/cg), for the evidence tracker that
tools/seen_builds.py feeds. load_catalog merges the builds we know of each species (assets/sets/seen_builds.json and
top_builds.json).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from pcsa.common.paths import assets_dir

from .evidence import points_of, stat_from_points, to_id


@dataclass
class Build:
    item: str  # "" holds nothing
    ability: str
    nature: str
    points: tuple[int, ...]  # by STATS
    moves: tuple[str, ...]
    prior: float
    label: str


@dataclass
class Dex:
    """CG's species, nature and move tables (assets/game/cg)."""

    base: dict[str, dict[str, int]] = field(default_factory=dict)
    natures: dict[str, tuple[str | None, str | None]] = field(default_factory=dict)
    nature_names: dict[str, str] = field(default_factory=dict)
    priority: dict[str, int] = field(default_factory=dict)

    @classmethod
    def load(cls) -> Dex:
        root = assets_dir() / "game" / "cg"
        read = lambda name: json.loads((root / f"{name}.json").read_text(encoding="utf-8"))[name]  # noqa: E731
        dex = cls()
        for sid, s in read("species").items():
            dex.base[sid] = dict(s.get("baseStats") or {})
        for n in read("natures"):
            dex.natures[n["id"]] = (n.get("plus"), n.get("minus"))
            dex.nature_names[n["id"]] = n["name"]
        dex.priority = {mid: int(m.get("priority") or 0) for mid, m in read("moves").items()}
        return dex

    def speed(self, species: str, build_nature: str, points: Sequence[int]) -> int | None:
        base = self.base.get(species)
        if not base or "spe" not in base:
            return None
        return stat_from_points(int(base["spe"]), int(points[5]), "spe", self.natures.get(build_nature, (None, None)))


def _read_sets(name: str) -> dict:
    path = assets_dir() / "sets" / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def load_catalog(seen: dict | None = None, top: dict | None = None) -> dict[str, list[Build]]:
    """species id -> its known builds, merged: a seen build's prior is its sightings, the top builds of a species
    share one sighting's worth by their ladder score."""
    seen = _read_sets("seen_builds.json") if seen is None else seen
    top = _read_sets("top_builds.json") if top is None else top
    merged: dict[str, dict[tuple, Build]] = {}

    def add(species: str, b: dict, prior: float, label: str) -> None:
        moves = tuple(sorted({to_id(m) for m in b.get("moves") or [] if m}))
        if not moves:
            return
        key = (to_id(b.get("item")), to_id(b.get("ability")), to_id(b.get("nature")), points_of(b.get("points")),
               moves)
        found = merged.setdefault(species, {}).get(key)
        if found is None:
            merged[species][key] = Build(key[0], key[1], key[2], key[3], moves, prior, label)
        else:
            found.prior += prior

    for sid, builds in (seen.get("species") or {}).items():
        for b in builds:
            add(to_id(sid), b, float(b.get("count") or 1), "seen")
    for name, entry in (top.get("species") or {}).items():
        builds = entry.get("builds") or []
        shares = np.array([10.0 ** float(b.get("score") or 0.0) for b in builds])
        shares = shares / shares.sum() if shares.sum() > 0 else shares
        for b, share in zip(builds, shares, strict=True):
            add(to_id(name), b, float(share), "top")
    return {s: list(v.values()) for s, v in merged.items()}

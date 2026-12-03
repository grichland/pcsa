"""Sprites -> Pokemon names, by the sprite network's vectors (sprite_net.py), in reference-frame coordinates.

A sprite is segmented, cropped to its silhouette, normalized (`feature`), embedded, and scored by cosine against one
reference vector per known view. Used for the six team-selection cards ("preview") and the battle-log rows ("log").
The matching flow takes any `Scorer`, so the sprite trainer can run its baseline matcher through the same steps.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

import cv2
import numpy as np

from pcsa.common import paths
from pcsa.phone import sprite_net

OPPONENT_BOXES = tuple((1815, 158 + 126 * i, 1958, 268 + 126 * i) for i in range(6))
LOG_SPRITE_COLUMN = (390, 545)
SIZE = sprite_net.SIZE
BG_DISTANCE = 60
STREAK_HUE, STREAK_SAT = 8, 120
DIM_LEVEL, CARD_LEVEL = 70, 135
MIN_PIXELS = 30
MIN_SPECK = 12
# A log sprite scoring under the calibrated minimum is still taken when no other species comes near: on the moto g
# play (720 px, a dimmed top row) the right species scored 0.697 at the lowest and another species 0.551 at the most
# (2 Dec 2026, 81 rows); no roster or shiny-palette query is taken wrongly by it (docs/reg-md.md).
CLEAR_MIN_SCORE, CLEAR_MARGIN = 0.65, 0.15
# Mega Latias and Mega Latios are one sprite but for the eye: yellow / red (shiny: grey-teal / orange). Lab of a
# window at EYE_AT of the silhouette's box, measured on the menu sprites drawn at log size; read only on a sprite at
# least EYE_MIN_WIDTH reference px wide, and only when one species is clearly nearer (324 synthetic renders at log
# size, 70-110 native px, offsets of 0-2 px, both palettes: 324 right, 0 wrong; docs/reg-md.md).
TWIN_EYES = {
    "Latias-Mega": ((136.0, 134.4, 124.6), (141.2, 112.8, 145.0)),
    "Latios-Mega": ((121.8, 144.8, 118.2), (133.4, 120.1, 153.0)),
}
# EYE_MARGIN: the eye is read through the translucent log panel, so the backdrop tints it: over 45 saved Mega Latias /
# Latios rows it chose wrongly 10 times, at ratios from 0.29 to 0.88 (run 20261203-093959-tower: Mega Latias as Latios
# at 0.80 and 0.84), and never below 0.2. Above it the sprite stays both twins; the row's text names the species.
EYE_AT, EYE_MIN_WIDTH, EYE_MARGIN, EYE_RADIUS = (0.203, 0.309), 100, 0.2, 0.012
TWIN_BLOCK = 512
TWIN_COSINE = 0.999  # two species' references this close are one picture (Mega Latias / Mega Latios: 0.9998)


@dataclass(frozen=True)
class Feature:
    mask: np.ndarray  # SIZE x SIZE float32 silhouette in [0, 1]
    lab: np.ndarray  # SIZE x SIZE x 3 float32 Lab
    aspect: float


@dataclass(frozen=True)
class SlotMatch:
    slot: int
    box: tuple[int, int, int, int]
    top: tuple[tuple[str, float], ...]  # index names incl. form, best first
    species: tuple[tuple[str, float], ...]  # base names, best first

    @property
    def name(self) -> str:
        return self.top[0][0] if self.top else ""


class Scorer(Protocol):
    names: list[str]
    base_names: dict[str, str]

    def score(self, features: list[Feature]) -> np.ndarray:
        """(len(features), len(names)) similarity of each feature to each reference view."""
        ...


# Features ----------------------------------------------------------------------------------------
def border_colour(crop: np.ndarray) -> np.ndarray:
    border = np.concatenate(
        [crop[:3].reshape(-1, 3), crop[-3:].reshape(-1, 3), crop[:, :3].reshape(-1, 3), crop[:, -3:].reshape(-1, 3)]
    )
    return np.median(border, axis=0)


def segment(crop: np.ndarray, background=None, light_streaks: bool = False) -> np.ndarray:
    """Boolean silhouette: pixels away from the background colour, specks dropped, holes filled."""
    colour = border_colour(crop) if background is None else np.asarray(background)
    mask = np.abs(crop.astype(np.int16) - colour.astype(np.int16)).sum(axis=2) > BG_DISTANCE
    if light_streaks:
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).astype(np.int16)
        pixel = np.asarray(colour, dtype=np.uint8).reshape(1, 1, 3)
        bg_hue = int(cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)[0, 0, 0])
        hue_gap = np.abs(hsv[..., 0] - bg_hue)
        hue_gap = np.minimum(hue_gap, 180 - hue_gap)
        mask &= ~((hue_gap <= STREAK_HUE) & (hsv[..., 1] >= STREAK_SAT))
    mask = mask.astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return np.zeros(mask.shape, bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    x, y, w, h = (stats[1:, i] for i in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
    on_border = (x == 0) | (y == 0) | (x + w == mask.shape[1]) | (y + h == mask.shape[0])
    keep = (
        np.flatnonzero((areas >= max(MIN_SPECK, 0.03 * areas.max())) & ~(on_border & (areas < 0.2 * areas.max()))) + 1
    )
    mask = np.isin(labels, keep).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    flood = np.pad(mask, 1).copy()
    cv2.floodFill(flood, None, (0, 0), 1)
    holes = (flood == 0)[1:-1, 1:-1]
    return (mask > 0) | holes


def feature(crop: np.ndarray, background=None, light_streaks: bool = False) -> Feature | None:
    mask = segment(crop, background, light_streaks)
    ys, xs = np.nonzero(mask)
    if len(ys) < MIN_PIXELS:
        return None
    top, bottom, left, right = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    h, w = bottom - top, right - left
    scale = (SIZE - 2) / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    y0, x0 = (SIZE - nh) // 2, (SIZE - nw) // 2
    sub = crop[top:bottom, left:right].copy()
    sub_mask = mask[top:bottom, left:right].astype(np.float32)
    sub[sub_mask == 0] = 0
    small_mask = cv2.resize(sub_mask, (nw, nh), interpolation=cv2.INTER_AREA)
    bgr = cv2.resize(sub.astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA)
    bgr = np.clip(bgr / np.maximum(small_mask, 1e-3)[..., None], 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    out_mask = np.zeros((SIZE, SIZE), np.float32)
    out_lab = np.zeros((SIZE, SIZE, 3), np.float32)
    out_mask[y0 : y0 + nh, x0 : x0 + nw] = small_mask
    out_lab[y0 : y0 + nh, x0 : x0 + nw] = lab
    return Feature(out_mask, out_lab, w / h)


def undim(crop: np.ndarray) -> np.ndarray:
    level = float(border_colour(crop).max())
    if level >= DIM_LEVEL or level <= 0:
        return crop
    return np.clip(crop.astype(np.float32) * (CARD_LEVEL / level), 0, 255).astype(np.uint8)


def top(scorer: Scorer, scores: np.ndarray, k: int, species: bool = False) -> list[tuple[str, float]]:
    out, seen = [], set()
    for i in np.argsort(-scores, kind="stable"):
        label = scorer.base_names[scorer.names[i]] if species else scorer.names[i]
        if label not in seen:
            seen.add(label)
            out.append((label, round(float(scores[i]), 4)))
            if len(out) == k:
                break
    return out


# The network --------------------------------------------------------------------------------------
class NetScorer:
    def __init__(self, net: sprite_net.SpriteNet, domain: str) -> None:
        self.net = net
        refs = net.references[domain]
        self.names, self.base_names, self.vectors = refs.names, refs.base_names, refs.vectors

    @property
    def twins(self) -> dict[str, frozenset[str]]:
        """Base species -> the other species with a reference that is the same picture (no matcher can split them)."""
        if not hasattr(self, "_twins"):
            out: dict[str, set[str]] = {}
            pairs = []
            for start in range(0, len(self.vectors), TWIN_BLOCK):  # in blocks: thousands of views
                block = self.vectors[start : start + TWIN_BLOCK] @ self.vectors.T
                pairs += [(start + i, j) for i, j in np.argwhere(block >= TWIN_COSINE) if start + i < j]
            for i, j in pairs:
                a, b = self.base_names[self.names[i]], self.base_names[self.names[j]]
                if a != b:
                    out.setdefault(a, set()).add(b)
                    out.setdefault(b, set()).add(a)
            self._twins = {k: frozenset(v) for k, v in out.items()}
        return self._twins

    def score(self, features: list[Feature]) -> np.ndarray:
        if not features:
            return np.zeros((0, len(self.names)), np.float32)
        vectors = self.net.embed(
            np.stack([f.mask for f in features]),
            np.stack([f.lab for f in features]),
            np.array([f.aspect for f in features]),
        )
        return vectors @ self.vectors.T


@lru_cache(maxsize=1)
def network() -> sprite_net.SpriteNet:
    return sprite_net.load(paths.assets_dir() / "sprites" / "sprite_net.json")


@lru_cache(maxsize=2)
def scorer(domain: str) -> NetScorer:
    """ "preview" (team selection cards) or "log" (battle-log rows), loaded once."""
    return NetScorer(network(), domain)


# Team preview ------------------------------------------------------------------------------------
def preview_features(reference: np.ndarray) -> list[Feature | None]:
    """The six opponent cards of a reference-size team-selection frame (None: nothing segmented)."""
    return [feature(undim(reference[box[1] : box[3], box[0] : box[2]]), light_streaks=True) for box in OPPONENT_BOXES]


def preview_matches(features: list[Feature | None], lib: Scorer, k: int = 3) -> list[SlotMatch]:
    present = [f for f in features if f is not None]
    scores = iter(lib.score(present))
    out = []
    for i, (box, f) in enumerate(zip(OPPONENT_BOXES, features, strict=True)):
        if f is None:
            out.append(SlotMatch(i, box, (), ()))
        else:
            row = next(scores)
            out.append(SlotMatch(i, box, tuple(top(lib, row, k)), tuple(top(lib, row, k, species=True))))
    return out


def match_team_preview(reference: np.ndarray, k: int = 3, lib: Scorer | None = None) -> list[SlotMatch]:
    """Each card read with and without the light-streak filter, keeping the read whose best match is stronger: the
    filter strips pixels of the card's own hue, which is a red sprite's body (a Krookodile read as Houndoom at 0.51
    with it, Krookodile at 0.81 without; moto g play, 2 Dec 2026)."""
    lib = lib or scorer("preview")
    filtered = preview_matches(preview_features(reference), lib, k)
    plain = preview_matches(
        [feature(undim(reference[b[1] : b[3], b[0] : b[2]])) for b in OPPONENT_BOXES], lib, k
    )
    return [
        p if p.top and (not f.top or p.top[0][1] > f.top[0][1]) else f for f, p in zip(filtered, plain, strict=True)
    ]


# Battle log ---------------------------------------------------------------------------------------
LogVariant = Feature | str  # a feature, or "none" (no sprite) / "clipped" (cut by the panel edge)


def log_variant(image: np.ndarray) -> LogVariant:
    mask = segment(image)
    if np.count_nonzero(mask) < MIN_PIXELS:
        return "none"
    if np.any(mask[:2]) or np.any(mask[-2:]) or np.any(mask[:, :2]) or np.any(mask[:, -2:]):
        return "clipped"
    found = feature(image)
    return "none" if found is None else found


def without_panel(image: np.ndarray) -> np.ndarray:
    """Arena patterns show through the panel's blue: paint them with the panel colour."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    panel = (hsv[:, :, 0] >= 118) & (hsv[:, :, 0] <= 138) & (hsv[:, :, 1] >= 110)
    cleaned = image.copy()
    cleaned[panel] = border_colour(image)
    return cleaned


def log_decision(
    variant: LogVariant, scores: np.ndarray | None, lib: Scorer, box: list[int], min_score: float, min_margin: float
) -> dict:
    result: dict = {"status": "unknown", "name": None, "base_name": None, "box": box, "candidates": []}
    if variant == "none":
        return {**result, "status": "none"}
    if variant == "clipped":
        return {**result, "reason": "clipped_sprite"}
    assert scores is not None
    candidates = top(lib, scores, 3)
    name, score = candidates[0]
    margin = score - candidates[1][1] if len(candidates) > 1 else score
    species = top(lib, scores, 2, species=True)  # by base species: forms of one species do not compete
    species_margin = score - species[1][1] if len(species) > 1 else score
    result.update(candidates=candidates, score=score, margin=round(margin, 4))
    if _accepted(score, species_margin, min_score, min_margin):
        # a shiny Alcremie is white in every cream, the three Mega Tatsugiri share one sprite: the species is
        # certain, the form only when it also clears the margin over the other forms
        certain = _accepted(score, margin, min_score, min_margin)
        result.update(status="matched", name=name, base_name=lib.base_names[name], form_certain=certain)
        return result
    twins = getattr(lib, "twins", {}).get(lib.base_names[name], frozenset())
    if twins and species[1][0] in twins:  # the runner-up shares this sprite: say both, claim neither
        rest = [v for b, v in top(lib, scores, len(twins) + 2, species=True) if b != species[0][0] and b not in twins]
        if _accepted(score, score - (rest[0] if rest else 0.0), min_score, min_margin):
            group = sorted({lib.base_names[name], *twins})
            result.update(status="twin", reason="same_sprite", twins=group)
    return result


def _accepted(score: float, margin: float, min_score: float, min_margin: float) -> bool:
    return (score >= min_score and margin >= min_margin) or (score >= CLEAR_MIN_SCORE and margin >= CLEAR_MARGIN)


def _eye(crop: np.ndarray) -> np.ndarray | None:
    ys, xs = np.nonzero(segment(crop))
    if not len(xs) or xs.max() + 1 - xs.min() < EYE_MIN_WIDTH:
        return None
    x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    cx, cy = round(x1 + EYE_AT[0] * (x2 - x1)), round(y1 + EYE_AT[1] * (y2 - y1))
    r = max(1, round(EYE_RADIUS * (x2 - x1)))
    window = np.ascontiguousarray(crop[cy - r : cy + r + 1, cx - r : cx + r + 1])
    return cv2.cvtColor(window, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32).mean(axis=0)


def by_eye(crop: np.ndarray, result: dict) -> dict:
    """A twin answer (Mega Latias / Mega Latios) settled by the eye's colour when it is clear; else unchanged."""
    names = [n for n in TWIN_EYES if n.split("-")[0] in result.get("twins", ())]
    colour = _eye(crop) if len(names) == len(TWIN_EYES) else None
    if colour is None:
        return result

    def distance(lab: tuple) -> float:
        return float(np.linalg.norm(colour[1:] - np.asarray(lab[1:])) + 0.3 * abs(colour[0] - lab[0]))

    near = {n: min(distance(t) for t in TWIN_EYES[n]) for n in names}
    best = min(near, key=lambda n: near[n])
    if near[best] >= EYE_MARGIN * min(v for n, v in near.items() if n != best):
        return result
    return {**result, "status": "matched", "name": best, "base_name": best.split("-")[0], "form_certain": True,
            "settled_by": "eye"}  # fmt: skip


def needs_cleaning(raw: dict) -> bool:
    return raw["status"] not in ("matched", "none")


def pick(raw: dict, cleaned: dict) -> dict:
    return cleaned if cleaned["status"] != "unknown" or cleaned.get("score", 0) > raw.get("score", 0) else raw


def match_log_row(
    reference: np.ndarray,
    bounds: tuple[int, int],
    *,
    lib: Scorer | None = None,
    min_score: float | None = None,
    min_margin: float | None = None,
) -> dict:
    """The sprite at the left of one battle-log row: matched, none, or unknown."""
    lib = lib or scorer("log")
    min_score = network().log_min_score if min_score is None else min_score
    min_margin = network().log_min_margin if min_margin is None else min_margin
    top_y, bottom_y = bounds
    image = reference[top_y:bottom_y, LOG_SPRITE_COLUMN[0] : LOG_SPRITE_COLUMN[1]]
    box = [LOG_SPRITE_COLUMN[0], top_y, LOG_SPRITE_COLUMN[1], bottom_y]

    def decide(crop: np.ndarray) -> dict:
        variant = log_variant(crop)
        scores = lib.score([variant])[0] if isinstance(variant, Feature) else None
        result = log_decision(variant, scores, lib, box, min_score, min_margin)
        return by_eye(crop, result) if result["status"] == "twin" else result

    raw = decide(image)
    return pick(raw, decide(without_panel(image))) if needs_cleaning(raw) else raw


def combine_observations(first: dict | None, second: dict | None) -> dict | None:
    """Keep clear observations across overlapping log views; conflicting matches become unknown."""
    if not first:
        return second
    if not second:
        return first
    if first.get("reason") == "conflicting_sprites" or second.get("reason") == "conflicting_sprites":
        return first if first.get("reason") == "conflicting_sprites" else second
    if first["status"] == second["status"] == "matched" and first["name"] != second["name"]:
        return {
            "status": "unknown",
            "name": None,
            "base_name": None,
            "reason": "conflicting_sprites",
            "observations": [first, second],
        }
    return first if first["status"] == "matched" else second

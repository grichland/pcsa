"""Device profiles: the Samsung's measured regions sit inside their controls on its saved frames, the moto g play's
taps are untouched, and `pcsa calibrate` keeps a profile's hand-measured part."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from pcsa.common import paths
from pcsa.common.config import Rect, ScreenConfig, Viewport, load_config
from pcsa.phone import log_panel as lp
from pcsa.phone.profile import DeviceProfile, hand_written, load_profile, recalibrated, save_profile

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
FRAMES = FIXTURES / "samsung"
SAMSUNG, MOTO = "SM-S948U1", "moto g play - 2026"
MARGIN = 8  # reference px between a tap region and its control's edge, on every side
FILL_STEP = 90  # L1 colour distance that ends a control's fill


def frame(name: str) -> np.ndarray:
    path = FRAMES / name
    if not path.is_file():
        pytest.skip(f"{name} is a local-only capture from run 20261204-222454-run (kept out of the repo)")
    image = cv2.imread(str(path))
    assert image is not None
    return image


def screen_and_viewport(model: str) -> tuple[ScreenConfig, Viewport]:
    profile = load_profile(model)
    assert profile is not None
    return profile.screen(load_config(paths.config_dir() / "agent.yaml").screen), profile.viewport


def rect(name: str) -> Rect:
    screen, viewport = screen_and_viewport(SAMSUNG)
    return screen.resolve(name, viewport)


def walk(img: np.ndarray, x: int, y: int, dx: int, dy: int) -> int:
    """Pixels from (x, y) to where the colour leaves the fill there (two pixels in a row)."""
    fill = np.median(img[y - 2 : y + 3, x - 2 : x + 3].reshape(-1, 3).astype(int), axis=0)
    height, width = img.shape[:2]

    def far(k: int) -> bool:
        px, py = x + dx * k, y + dy * k
        return not (0 <= px < width and 0 <= py < height) or np.abs(img[py, px].astype(int) - fill).sum() > FILL_STEP

    return next(k for k in range(400) if far(k) and far(k + 1))


# control: (frame, seed y and columns for the vertical walks, rows and the left / right seeds for the horizontal ones)
PILLS = {
    "log_back": ("00362-peek-wait.jpg", 1033, (1680, 1720, 1870, 1920), (1020, 1033, 1045), (1700, 1900)),
    "view_log": ("00090-poll-action.jpg", 361, (160, 200, 400, 440), (350, 361, 375), (180, 420)),
    "move_back": ("00096-peek-moves.jpg", 1045, (1900, 1960, 2120, 2170), (1030, 1045, 1060), (1950, 2150)),
    "move_info": ("00096-peek-moves.jpg", 440, (1900, 1950, 2140, 2170), (430, 440, 450), (1930, 2160)),
    "party_back": ("00097-switch-party.jpg", 1020, (1760, 1820, 2000, 2050), (1005, 1020, 1035), (1800, 2000)),
    "team_done": ("00019-poll-team_select.jpg", 946, (570, 690, 740), (935, 946, 958), (570, 690)),
    "team_details_back": ("00002-poll-lobby.jpg", 29, (236, 240, 245, 250), (24, 29, 34), (245, 300)),
}
CIRCLES = {"fight": ("00090-poll-action.jpg", (2132, 677)), "pokemon": ("00090-poll-action.jpg", (2044, 892))}
CIRCLE_START = 72  # past the icon in the middle
ICONS = {"mega": ("00096-peek-moves.jpg", (1400, 820, 1580, 965), 180)}
ARROWS = {"log_prev": (960, 40, 1030, 140), "log_next": (1310, 40, 1380, 140)}  # thin glyphs: on their core


def pill(img: np.ndarray, spec: tuple) -> tuple[int, int, int, int]:
    _, seed_y, columns, rows, (lx, rx) = spec
    top = max(seed_y - walk(img, x, seed_y, 0, -1) for x in columns)
    bottom = min(seed_y + walk(img, x, seed_y, 0, 1) for x in columns)
    left = max(lx - walk(img, lx, y, -1, 0) for y in rows)
    right = min(rx + walk(img, rx, y, 1, 0) for y in rows)
    return left, top, right, bottom


def blob(img: np.ndarray, area: tuple[int, int, int, int], threshold: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = area
    mask = (img[y1:y2, x1:x2].min(axis=2) > threshold).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    x, y, w, h, _ = stats[1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))]
    return x1 + x, y1 + y, x1 + x + w - 1, y1 + y + h - 1


def assert_inside(name: str, r: Rect, control: tuple[int, int, int, int], margin: int = MARGIN) -> None:
    left, top, right, bottom = control
    margins = (r.x1 - left, r.y1 - top, right - r.x2, bottom - r.y2)
    assert min(margins) >= margin, f"{name} {r} in control {control}: margins {margins}"


@pytest.mark.parametrize("name", sorted(PILLS))
def test_samsung_pill_regions_sit_inside_their_pills(name: str) -> None:
    spec = PILLS[name]
    assert_inside(name, rect(name), pill(frame(spec[0]), spec))


@pytest.mark.parametrize("name", sorted(CIRCLES))
def test_samsung_round_buttons_hold_their_regions_corners(name: str) -> None:
    img, (cx, cy) = frame(CIRCLES[name][0]), CIRCLES[name][1]
    r = rect(name)
    for x, y in ((r.x1, r.y1), (r.x2, r.y1), (r.x1, r.y2), (r.x2, r.y2)):
        distance = float(np.hypot(x - cx, y - cy))
        dx, dy = (x - cx) / distance, (y - cy) / distance
        fill = np.median(img[cy - 2 : cy + 3, cx - 2 : cx + 3].reshape(-1, 3).astype(int), axis=0)
        sx, sy = round(cx + CIRCLE_START * dx), round(cy + CIRCLE_START * dy)
        fill = np.median(img[sy - 2 : sy + 3, sx - 2 : sx + 3].reshape(-1, 3).astype(int), axis=0)
        edge = next(
            k for k in range(CIRCLE_START, 200)
            if np.abs(img[round(cy + k * dy), round(cx + k * dx)].astype(int) - fill).sum() > FILL_STEP
        )  # fmt: skip
        assert edge - distance >= MARGIN, f"{name} corner ({x}, {y}) is {edge - distance:.0f} px from the edge"


@pytest.mark.parametrize("name", sorted(ICONS))
def test_samsung_mega_region_sits_on_the_icon(name: str) -> None:
    image, area, threshold = ICONS[name]
    assert_inside(name, rect(name), blob(frame(image), area, threshold))


@pytest.mark.parametrize("name", sorted(ARROWS))
def test_samsung_log_arrows_are_centred_on_their_glyphs(name: str) -> None:
    left, top, right, bottom = blob(frame("00362-peek-wait.jpg"), ARROWS[name], 100)
    r = rect(name)
    assert left <= r.x1 and r.x2 <= right, f"{name} {r} off the glyph x {left}-{right}"
    assert r.y1 - top >= MARGIN and bottom - r.y2 >= MARGIN, f"{name} {r} vs glyph y {top}-{bottom}"


def test_every_samsung_override_is_measured_here_and_names_a_screen_region() -> None:
    profile = load_profile(SAMSUNG)
    assert profile is not None
    base = load_config(paths.config_dir() / "agent.yaml").screen
    assert set(profile.regions) <= set(base.regions)
    assert set(profile.regions) == set(PILLS) | set(CIRCLES) | set(ICONS) | set(ARROWS)


def test_samsung_exit_circle_covers_the_battle_exit_pill_and_no_battle_region() -> None:
    screen, viewport = screen_and_viewport(SAMSUNG)
    exit_circle = [c for c in screen.forbidden if c.battle_only]
    assert len(exit_circle) == 1
    cx, cy, radius = exit_circle[0].x * 2340, exit_circle[0].y * 1080, exit_circle[0].r * 2340
    for x, y in ((183, 59), (332, 59), (257, 36), (257, 83)):  # the pill's ends, top and foot (run frames)
        assert np.hypot(x - cx, y - cy) <= radius - MARGIN
    for name, value in screen.regions.items():
        rects = [] if not isinstance(value, list) and value.relative else (
            [screen.resolve(name, viewport, i) for i in range(len(value))] if isinstance(value, list)
            else [screen.resolve(name, viewport)]
        )  # fmt: skip
        for r in rects:
            nearest = np.hypot(min(max(cx, r.x1), r.x2) - cx, min(max(cy, r.y1), r.y2) - cy)
            assert nearest > radius or name == "team_details_back", name  # a menu region: the circle is battle-only


def test_samsung_log_track_top_reads_a_page_top_as_the_top() -> None:
    profile = load_profile(SAMSUNG)
    assert profile is not None and profile.log_track_top == 16
    scroll, thumb, at_top, _, present = lp.scrollbar(frame("battle-3-visit07-5.jpg"), profile.log_track_top)
    assert present and thumb[0] == 150 and at_top and scroll == 0.0


def test_moto_profile_resolves_to_the_same_pixels_as_before() -> None:
    golden = json.loads((FIXTURES / "profiles" / "moto_g_play_regions.json").read_text(encoding="utf-8"))
    screen, viewport = screen_and_viewport(MOTO)
    regions = {}
    for name, value in screen.regions.items():
        if isinstance(value, list):
            regions[name] = [list(screen.resolve(name, viewport, i).model_dump().values()) for i in range(len(value))]
        elif value.relative:
            regions[name] = value.model_dump()
        else:
            regions[name] = list(screen.resolve(name, viewport).model_dump().values())
    assert regions == golden["regions"]
    assert [c.model_dump() for c in screen.forbidden] == golden["forbidden"]
    profile = load_profile(MOTO)
    assert profile is not None and profile.log_track_top == 16


@pytest.fixture
def devices(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(paths, "config_dir", lambda: tmp_path)
    (tmp_path / "devices").mkdir()
    return tmp_path / "devices"


@pytest.mark.parametrize("model,file", [(MOTO, "moto_g_play_-_2026.yaml"), (SAMSUNG, "SM-S948U1.yaml")])
def test_calibrate_keeps_a_profiles_hand_measured_part_as_written(devices: Path, model: str, file: str) -> None:
    source = (paths.repo_root() / "config" / "devices" / file).read_text(encoding="utf-8")
    (devices / file).write_text(source, encoding="utf-8")
    previous = load_profile(model)
    assert previous is not None
    measured = DeviceProfile.full_frame(model, *previous.frame_size).model_copy(
        update={"viewport": previous.viewport, "note": "recalibrated"}
    )
    profile = recalibrated(measured, previous)
    save_profile(profile)
    written = (devices / file).read_text(encoding="utf-8")
    assert load_profile(model) == profile and profile.note == "recalibrated"
    assert (profile.regions, profile.forbidden, profile.log_track_top) == (
        previous.regions, previous.forbidden, previous.log_track_top
    )  # fmt: skip
    kept = hand_written(source)
    assert kept.startswith("# ") and "regions:" in kept and written.endswith(kept)  # comments kept


def test_calibrating_a_new_phone_writes_a_plain_profile(devices: Path) -> None:
    profile = recalibrated(DeviceProfile.full_frame("new phone", 2340, 1080), None)
    save_profile(profile)
    assert load_profile("new phone") == profile
    data = yaml.safe_load((devices / "new_phone.yaml").read_text(encoding="utf-8"))
    assert data["regions"] == {} and data["log_track_top"] == 0

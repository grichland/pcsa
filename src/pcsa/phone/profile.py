"""Per-phone profile: where the game draws inside the captured frame. Written by `pcsa calibrate`."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

import yaml
from pydantic import Field, ValidationError

from pcsa.common import paths
from pcsa.common.config import Circle, Region, ScreenConfig, Strict, Viewport
from pcsa.common.errors import ConfigError


class DeviceProfile(Strict):
    model: str
    frame_size: tuple[int, int]
    viewport: Viewport
    calibrated_at: str = ""
    note: str = ""
    # Measured on this phone where the game anchors a control to the screen's edge, so screen.yaml's place for it
    # (viewport fractions, measured on the reference phone) is off: replaces those regions and the forbidden circles
    regions: dict[str, Region | list[Region]] = Field(default_factory=dict)
    forbidden: list[Circle] | None = None
    # Reference px between the battle log's scrollbar strip top and where this phone's thumb stops at the page top
    log_track_top: int = 0

    def screen(self, base: ScreenConfig) -> ScreenConfig:
        """screen.yaml with this phone's measured regions and forbidden circles in place."""
        return base.model_copy(
            update={
                "regions": {**base.regions, **self.regions},
                "forbidden": base.forbidden if self.forbidden is None else self.forbidden,
            }
        )

    @classmethod
    def full_frame(cls, model: str, width: int, height: int, note: str = "") -> DeviceProfile:
        return cls(
            model=model,
            frame_size=(width, height),
            viewport=Viewport.of_frame(width, height),
            calibrated_at=datetime.now(UTC).isoformat(timespec="seconds"),
            note=note,
        )


MEASURED = ("model", "frame_size", "viewport", "calibrated_at", "note")  # what `pcsa calibrate` measures
HAND_MEASURED = ("regions", "forbidden", "log_track_top")
TOP_KEY = re.compile(r"([A-Za-z_]\w*):")


def recalibrated(measured: DeviceProfile, previous: DeviceProfile | None) -> DeviceProfile:
    """A new calibration with the previous profile's hand-measured regions, forbidden circles and log track."""
    if previous is None:
        return measured
    return measured.model_copy(update={key: getattr(previous, key) for key in HAND_MEASURED})


def hand_written(text: str) -> str:
    """A profile file from its first key that calibration does not write, with the comments just above it."""
    lines = text.splitlines(keepends=True)
    for i, line in enumerate(lines):
        key = TOP_KEY.match(line)
        if key and key[1] not in MEASURED:
            while i > 0 and lines[i - 1].startswith("#"):
                i -= 1
            return "".join(lines[i:])
    return ""


def profile_path(model: str) -> Path:
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in model)
    return paths.config_dir() / "devices" / f"{safe}.yaml"


def load_profile(model: str) -> DeviceProfile | None:
    path = profile_path(model)
    if not path.is_file():
        return None
    try:
        return DeviceProfile.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except ValidationError as error:
        raise ConfigError(f"invalid device profile {path}: {error}") from None


def save_profile(profile: DeviceProfile) -> Path:
    """Writes the profile; an existing file's hand-written part is kept as written (comments too) when it holds the
    same regions, forbidden circles and log track as the profile."""
    path = profile_path(profile.model)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(profile.model_dump(mode="json", include=set(MEASURED)), sort_keys=False)
    kept = hand_written(path.read_text(encoding="utf-8")) if path.is_file() else ""
    if kept and _reads_as(text + kept, profile):
        text += kept
    else:
        text = yaml.safe_dump(profile.model_dump(mode="json"), sort_keys=False)
    path.write_text(text, encoding="utf-8")
    return path


def _reads_as(text: str, profile: DeviceProfile) -> bool:
    try:
        return DeviceProfile.model_validate(yaml.safe_load(text)) == profile
    except (yaml.YAMLError, ValidationError):
        return False

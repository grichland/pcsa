"""The screen layout settings (config/screen.yaml): regions in viewport fractions and the forbidden circles."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Region(Strict):
    """A rectangle in viewport fractions (0..1). `relative` regions are offsets from another point."""

    x: float
    y: float
    w: float
    h: float
    relative: bool = False

    @field_validator("w", "h")
    @classmethod
    def _positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("width and height must be positive")
        return value


class Circle(Strict):
    x: float
    y: float
    r: float
    battle_only: bool = False  # checked on battle screens only: a menu control shares the spot (moto g play)


class Viewport(Strict):
    """Where the game draws inside the captured frame, in pixels. Default: the whole frame."""

    x: int = 0
    y: int = 0
    w: int
    h: int

    @classmethod
    def of_frame(cls, width: int, height: int) -> Viewport:
        return cls(w=width, h=height)


class Rect(Strict):
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def center(self) -> tuple[int, int]:
        return (self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2

    def contains(self, x: float, y: float) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


class ScreenConfig(Strict):
    regions: dict[str, Region | list[Region]]
    forbidden: list[Circle] = Field(default_factory=list)

    def region(self, name: str, index: int | None = None) -> Region:
        value = self.regions[name]
        if isinstance(value, list):
            if index is None:
                raise KeyError(f"{name} is a list of regions; an index is required")
            return value[index]
        if index is not None:
            raise KeyError(f"{name} is a single region")
        return value

    def resolve(self, name: str, viewport: Viewport, index: int | None = None) -> Rect:
        region = self.region(name, index)
        if region.relative:
            raise ValueError(f"{name} is relative to another point; use resolve_relative")
        return self._rect(region, viewport, 0.0, 0.0)

    def resolve_relative(self, name: str, viewport: Viewport, origin: tuple[float, float]) -> Rect:
        """A relative region placed against an origin given in viewport fractions."""
        region = self.region(name)
        return self._rect(region, viewport, origin[0], origin[1])

    @staticmethod
    def _rect(region: Region, viewport: Viewport, ox: float, oy: float) -> Rect:
        return Rect(
            x1=round(viewport.x + (ox + region.x) * viewport.w),
            y1=round(viewport.y + (oy + region.y) * viewport.h),
            x2=round(viewport.x + (ox + region.x + region.w) * viewport.w),
            y2=round(viewport.y + (oy + region.y + region.h) * viewport.h),
        )

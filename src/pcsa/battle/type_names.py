"""The 18 types, and a type name as a log or battle message gave it."""

from __future__ import annotations

TYPE_NAMES = ("normal", "fire", "water", "electric", "grass", "ice", "fighting", "poison", "ground", "flying",
              "psychic", "bug", "rock", "ghost", "dragon", "dark", "steel", "fairy")  # fmt: skip
MIN_PART = 2  # letters of a clipped type name worth matching ("ce" for Ice)


def type_name(read: str) -> str | None:
    """A type as read, or the one type it is a clipped part of ("ce": Ice, run 20261204-223310-run battle 4 turn 8,
    the mid-turn reader's "transformed into the ce type!"); None when no single type fits."""
    text = read.strip().lower()
    if text in TYPE_NAMES:
        return text
    fits = [t for t in TYPE_NAMES if len(text) >= MIN_PART and text in t]
    return fits[0] if len(fits) == 1 else None

"""A frame turned the wrong way (portrait while the game draws landscape): another app, or the game itself.

Android's update screen opened over a battle in portrait (moto g play, 2 Dec 2026), but so did one frame of the game's
own send-out animation (run 20261204-150507-run, frame 00050: Greninja, 720x1604, mid-battle). The orientation alone
cannot tell them apart; the phone's focused window can, and it is asked only for such frames.
"""

from __future__ import annotations

from collections.abc import Callable

from pcsa.common.types import Observation, Screen


def turned_frame(size: tuple[int, int], frame_id: str, game_in_front: Callable[[], bool] | None) -> Observation:
    """A transition when the phone says the game is focused; otherwise another app in front (never tapped)."""
    shape = f"{size[0]}x{size[1]}"
    if game_in_front is not None and game_in_front():
        return Observation(Screen.TRANSITION, size, frozenset(), {}, f"the game in a portrait frame ({shape})", (),
                           frame_id)  # fmt: skip
    return Observation(Screen.FOREIGN, size, frozenset(), {}, f"another app in front ({shape})", (), frame_id)

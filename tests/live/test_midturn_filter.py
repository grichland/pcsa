"""The mid-turn reader keeps whole game messages only: every one ends in "!", "." or "?"; half-drawn text, ability
pop-ups and Android's own text over the game do not (run 20261203-132002-tower logged "& video transfer")."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from pcsa.live import midturn


@pytest.mark.parametrize(
    ("text", "kept"),
    [("Thomsz sent out Greninja!", True), ("It's super effective!", True), ("Mimikyu's disguise was busted.", True),
     ("& video transfer", False), ("AbilityBlaze", False), ("It's super effect", False)],
)  # fmt: skip
def test_only_whole_messages_are_kept(monkeypatch, text: str, kept: bool) -> None:
    monkeypatch.setattr(midturn, "text_crop", lambda box: box)
    monkeypatch.setattr(midturn.lp, "is_log_panel", lambda frame: False)
    reader = midturn.MidTurnReader(lambda at: [], None, lambda crop: (text, 0.99), SimpleNamespace(now=lambda: 0.0))
    box = np.zeros((130, 1380, 3), np.uint8)
    image = np.zeros((1080, 1920, 3), np.uint8)
    reader._look(box, 1.0, image)  # the first sight of the box
    reader._look(box, 2.0, image)  # still: read
    assert [m.text for m in reader.messages] == ([text] if kept else [])

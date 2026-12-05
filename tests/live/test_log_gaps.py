"""Gap recovery after the climb: two views at one scroll position have nothing between them to scan. No OCR."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from pcsa.common.clock import Deadline, FakeClock
from pcsa.common.config import load_config
from pcsa.live import log_reader
from pcsa.live.fake_log import FakeLogBook, LogPage
from pcsa.live.log_collector import Collected
from tests.conftest import REPO
from tests.live.test_log_pages import Rig


@pytest.fixture
def rig(tmp_path) -> Rig:
    config = load_config(REPO / "config" / "agent.yaml", environ={})
    book = FakeLogBook({6: LogPage([FakeLogBook.panel_frame((2340, 1080))])}, 6, FakeClock(), open=True, turn=6)
    return Rig(config, tmp_path, None, book, last_turn=5)


def recover(rig: Rig, monkeypatch, views: list, gap_while: int) -> int:
    """Runs the recovery with a gap between the first two views while fewer than `gap_while` views; the drags."""
    drags: list = []
    device = rig.reader.phone.device
    monkeypatch.setattr(device, "drag", lambda *a, **k: drags.append(a))
    monkeypatch.setattr(log_reader, "unverified_gaps", lambda vs: [(vs[0], vs[1])] if len(vs) < gap_while else [])
    monkeypatch.setattr(log_reader, "bridges_gap", lambda *a: True)
    monkeypatch.setattr(rig.reader, "_view", lambda frame, path: SimpleNamespace(scroll=0.3))
    collected = Collected(stop_reason="top_confirmed", panel_open=True, last_scroll=0.0)
    rig.reader._recover_gaps(rig.battle, 4, "battle-1/log-frames/visit04", collected, views, [], [],
                             Deadline.after(rig.clock, 60))  # fmt: skip
    return len(drags)


def test_two_views_at_one_scroll_position_are_not_scanned(rig: Rig, monkeypatch) -> None:
    """Run 20261204-222454-run battle 3 visit 7: four recovery drags between two reads of one page position."""
    views = [SimpleNamespace(scroll=0.0455), SimpleNamespace(scroll=0.0455)]
    assert recover(rig, monkeypatch, views, gap_while=99) == 0 and len(views) == 2


def test_a_gap_between_two_positions_is_still_scanned(rig: Rig, monkeypatch) -> None:
    views = [SimpleNamespace(scroll=0.0), SimpleNamespace(scroll=0.6)]
    assert recover(rig, monkeypatch, views, gap_while=3) == 1 and len(views) == 3

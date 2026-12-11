"""The log opened once more when the View Log tap kept nothing (run 20261203-132455-tower: Battle Info showed,
then the action screen, and the turn went unread). No OCR: a stub collection."""

from __future__ import annotations

import pytest

from pcsa.common.clock import FakeClock
from pcsa.common.config import load_config
from pcsa.live.fake_log import FakeLogBook
from pcsa.live.log_collector import Collected
from tests.conftest import REPO
from tests.live.test_log_pages import Rig


@pytest.mark.parametrize("opens", [True, False])
def test_the_log_is_opened_once_more_when_the_first_tap_kept_nothing(tmp_path, monkeypatch, opens: bool) -> None:
    config = load_config(REPO / "config" / "agent.yaml", ["log.paging.enabled=true"], environ={})
    rig = Rig(config, tmp_path, None, FakeLogBook({}, 6, FakeClock()), last_turn=5)
    calls: list[str] = []

    def collect(deadline, close=True, on_settled=None) -> Collected:
        calls.append("collect")
        return Collected(stop_reason="panel_not_open" if len(calls) == 1 or not opens else "settled_no_scrollbar")

    monkeypatch.setattr(rig.reader.collector, "collect", collect)
    monkeypatch.setattr(rig.reader.collector, "close", lambda collected, deadline=None: None)
    info = rig.visit()
    assert calls == ["collect", "collect"]  # once more, never a third time
    assert info.stop_reason == ("settled_no_scrollbar" if opens else "panel_not_open")

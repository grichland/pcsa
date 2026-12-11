"""An action visit whose View Log tap opened no panel (run 20261204-172904-run, battle 2, visit 6: the action screen
went within 2 s, the turn played out, and pcsa decided blind). Dropped when the screen left; decided, logged, when
the action screen is still up or the turn was dropped once already. No OCR: a stub log reader."""

from __future__ import annotations

from pathlib import Path

import pytest

from pcsa.common.config import Config
from pcsa.common.types import Screen
from pcsa.decide.api import Order
from pcsa.live.fake import Step
from pcsa.live.log_reader import LogVisit
from tests.live.test_turn import ACTION, START, TURN1, Choose, action_obs
from tests.live.turn_rig import FakeLogs, Rig

NO_PANEL = "no panel"


class Logs(FakeLogs):
    """The scripted visits; NO_PANEL is a visit whose View Log tap opened nothing."""

    def collect_log(self, b, visit: int, deadline) -> LogVisit:
        if self.visits and self.visits[0] == NO_PANEL:
            self.visits.pop(0)
            b.log.fail(f"visit {visit}: no readable log panel")
            return LogVisit(stop_reason="panel_not_open")
        return super().collect_log(b, visit, deadline)


@pytest.fixture
def rigs():
    made = []
    yield made
    for rig in made:
        rig.close()


def make(rigs, config: Config, tmp: Path, steps: list[Step], visits: list) -> tuple[Rig, Choose]:
    player = Choose(Order.move(1))
    rig = Rig(config, tmp, steps, [], player, move_peek="when_needed")
    rig.pipeline.logs = Logs(visits)  # type: ignore[assignment]
    rigs.append(rig)
    return rig, player


def test_a_visit_without_a_panel_whose_screen_left_is_dropped(config: Config, tmp_path: Path, rigs) -> None:
    rig, player = make(rigs, config, tmp_path, [Step(Screen.TRANSITION)], [START, NO_PANEL, TURN1])
    b = rig.battle
    rig.pipeline.action(b, action_obs(), rig.clock.now())
    taps = len(rig.taps())
    rig.pipeline.action(b, action_obs(), rig.clock.now())
    assert len(player.seen) == 1 and len(rig.records()) == 1 and len(rig.taps()) == taps  # no decision, no tap
    assert any(n["kind"] == "visit_dropped" for n in b.log.coverage)
    rig.pipeline.action(b, action_obs(), rig.clock.now(), repeated=True)  # the next action screen: rows read
    assert len(player.seen) == 2 and player.seen[-1].rows[-1].row_id == "1-3"
    rec = rig.records()[-1]
    assert rec["same_turn"] is False and rec["refused"] == [] and rec["peek"] != "retry"  # no taps since


@pytest.mark.parametrize("screen", [Screen.ACTION, Screen.TRANSITION])
def test_a_visit_without_a_panel_is_decided_when_it_must_be(
    config: Config, tmp_path: Path, rigs, screen: Screen
) -> None:
    """The action screen still up: decided without the rows. Left again in the same turn: decided this time."""
    rig, player = make(rigs, config, tmp_path, [ACTION if screen == Screen.ACTION else Step(screen)],
                       [START, NO_PANEL, NO_PANEL])  # fmt: skip
    b = rig.battle
    rig.pipeline.action(b, action_obs(), rig.clock.now())
    rig.pipeline.action(b, action_obs(), rig.clock.now())
    if screen != Screen.ACTION:
        assert len(player.seen) == 1  # the first visit without a panel was dropped
        rig.pipeline.action(b, action_obs(), rig.clock.now())
    assert len(player.seen) == 2 and rig.records()[-1]["log_quality"] == "gaps"

"""CG's own Session takes our "Go! X!" read after our pivot answer once its lost withdraw is added (run
20261204-171101-run battle-1 turn 3: the lone `enter` was left out, "own enter without withdraw"). Skipped when
champions_gym cannot be imported."""

from __future__ import annotations

import pytest

pytest.importorskip("champions_gym.live")

from champions_gym.live import Session  # noqa: E402

from pcsa.live.battle_events import BattleEvents  # noqa: E402
from pcsa.phone.log_merge import BattleLog  # noqa: E402
from pcsa.run.battle_state import BattleRecord  # noqa: E402
from tests.cg.test_live010_cg import PICKS, PREVIEW6, TAG, TEAM, msg, read  # noqa: E402


class Scripted:
    """Earthquake, then Garchomp at the pivot's replacement, then Golisopod."""

    def __init__(self) -> None:
        self.actions = [0, 9, 10]

    def choose_move(self, battle) -> int:
        return self.actions.pop(0)


def second_replacement(screen_events: list[dict] | None, messages: list[str]) -> tuple[Session, dict]:
    """Turn 2: our move, a replace request before any row (the pivot) answered Garchomp, the screen's messages,
    then the next replace request; the reply to it."""
    session = Session(player=Scripted())
    b = BattleRecord(1, TAG, TEAM.names, BattleLog(TAG), requested=list(PICKS), opponent_preview=PREVIEW6)
    events = BattleEvents(TAG, TEAM, PREVIEW6)
    session.handle({**events.start, "picks": list(PICKS)})
    session.handle(msg("preview_request", replay=True))
    read(b, 1, ["Kai sent out Glimmora!", "Go! Mamoswine!"])
    events.update(b)
    events.to_turn(2, b)
    session.handle(msg("events", events=list(events.events)))
    session.handle(msg("decision_request", seq=0, kind="turn"))
    session.handle(msg("decision_request", seq=1, kind="replace"))
    screen = events.screen_messages(2, messages, ("Garchomp",))
    assert screen is not None
    session.handle(screen if screen_events is None else {**screen, "events": screen_events})
    reply = session.handle(msg("decision_request", seq=2, kind="replace"))
    assert reply is not None
    return session, reply


def test_the_added_pivot_withdraw_takes_no_anomaly_and_garchomp_is_not_offered() -> None:
    for messages in (["Go! Garchomp!"], ["Go! Garchomp!", "Garchomp fainted!"]):
        session, reply = second_replacement(None, messages)
        assert session.anomalies == [] and reply["notes"]["screen_messages"] == len(messages) + 1
        assert reply["notes"]["legal"] == [8, 10]  # Mamoswine and Golisopod; Garchomp is in


def test_the_lone_enter_was_left_out() -> None:
    """What the run sent: CG leaves it out."""
    session, reply = second_replacement([{"k": "enter", "side": "own", "mon": "garchomp"}], ["Go! Garchomp!"])
    assert [a["what"] for a in session.anomalies] == [
        'screen_messages turn 2 event 0 {"k":"enter","mon":"garchomp","side":"own"}: own enter without withdraw; '
        "left out"
    ]
    assert reply["notes"]["screen_messages"] == 0

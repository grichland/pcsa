"""LIVE 0.10 against CG's own Session (champions_gym.live, player tower): pcsa's `crit` and `boost` with `to` take no
anomaly, and a `screen_messages` before a replacement is answered from CG's provisional copy (`notes.screen_messages`)
and leaves the Battle, once the turn's log rows come, as it is without it. Then whole battles on the scripted phone
with battle messages read mid-turn, `cg.mid_turn_events` on and off, against the fake CG and the real one (in process
and as a subprocess), and a CG restarted after the replacement that gets the screen_messages again in its place.
Skipped when champions_gym cannot be imported."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import ClassVar

import pytest

pytest.importorskip("champions_gym.live")

from champions_gym.live import Session  # noqa: E402

from pcsa.cg.adapter import CGPlayer  # noqa: E402
from pcsa.cg.fake_cg import FakeCG  # noqa: E402
from pcsa.cg.transport import TransportFailed  # noqa: E402
from pcsa.cg.view import view  # noqa: E402
from pcsa.common.clock import FakeClock  # noqa: E402
from pcsa.common.config import Config, load_config  # noqa: E402
from pcsa.common.paths import repo_root  # noqa: E402
from pcsa.events.live_check import message_problems  # noqa: E402
from pcsa.events.live_ids import VERSION  # noqa: E402
from pcsa.live.battle_events import BattleEvents  # noqa: E402
from pcsa.live.midturn import Message  # noqa: E402
from pcsa.live.turn import TurnPipeline  # noqa: E402
from pcsa.phone.log_merge import BattleLog  # noqa: E402
from pcsa.run.battle_state import BattleRecord  # noqa: E402
from tests.cg.helpers import ENTRY, fresh_fake  # noqa: E402
from tests.cg.real_session import Watched  # noqa: E402
from tests.cg.test_real_cg import Script, lines, tower_picks  # noqa: E402
from tests.configs import cg_config  # noqa: E402
from tests.live.battle_rig import OPPONENT, run_battles  # noqa: E402
from tests.live.turn_rig import TEAM  # noqa: E402

TAG = "b-live010"
PICKS = [4, 1, 2]  # Mamoswine leads; Garchomp and Golisopod behind
LEAD = TEAM.members[PICKS[0]].name
PREVIEW6 = tuple({"top": [[n, 0.9]], "species": [[n, 0.9]]} for n in OPPONENT)
TURN1 = ["Kai sent out Glimmora!", f"Go! {LEAD}!", f"Move: {LEAD} used Earthquake!",
         "HP Lost: Glimmora’s HP: 100% → 20%", "A critical hit!", "Move: The opposing Glimmora used Earth Power!",
         f"HP Lost: {LEAD}’s HP: 180 → 90", "The opposing Glimmora cut its own HP and maximized its Attack!"]  # fmt: skip
SHOWN = ["The opposing Glimmora used Earth Power!", "A critical hit!", f"{LEAD} fainted!"]  # turn 2, on screen
TURN2 = ["Move: The opposing Glimmora used Earth Power!", f"HP Lost: {LEAD}’s HP: 90 → 0", "A critical hit!",
         f"Fainted: {LEAD} fainted!", "Go! Garchomp!"]  # fmt: skip


def msg(type_: str, **fields) -> dict:
    return {"v": VERSION, "battle": TAG, "type": type_, **fields}


def read(b: BattleRecord, turn: int, rows: list[str]) -> None:
    b.log.turns.setdefault(turn, []).extend(rows)
    b.log.row_notes[turn] = [(None, None, ())] * len(b.log.turns[turn])
    b.log.visits.append({"visit": len(b.log.visits) + 1, "turn": turn, "appended": len(rows), "warnings": []})


class Fed:
    """One battle sent by hand to a fresh Session from pcsa's event list (live/battle_events.py): every reply and
    the Battle at each request kept."""

    def __init__(self) -> None:
        self.session = Session(player="tower")
        self.b = BattleRecord(1, TAG, TEAM.names, BattleLog(TAG), requested=list(PICKS), opponent_preview=PREVIEW6)
        self.events = BattleEvents(TAG, TEAM, PREVIEW6)
        self.sent = 0  # events already sent
        self.replies: list[dict | None] = []
        self.views: dict[int, dict] = {}

    def send(self, message: dict) -> dict | None:
        assert message_problems(message) == [], message
        reply = self.session.handle(message)
        self.replies.append(reply)
        if message["type"] == "decision_request":
            self.views[message["seq"]] = view(self.session.battle)
        return reply

    def rows(self, turn: int, rows: list[str], upto: int) -> None:
        """The log page's new rows, then `turn` events up to `upto`, as one events message."""
        read(self.b, turn, rows)
        self.events.update(self.b)
        self.events.to_turn(upto, self.b)
        new = list(self.events.events[self.sent :])
        self.sent = len(self.events.events)
        self.send(msg("events", events=new))

    def play(self, screen: bool) -> Fed:
        self.send({**self.events.start, "picks": list(PICKS)})
        self.send(msg("preview_request", replay=True))
        self.rows(1, TURN1[:2], 1)
        self.send(msg("decision_request", seq=0, kind="turn"))
        self.rows(1, TURN1[2:], 2)
        self.send(msg("decision_request", seq=1, kind="turn"))
        if screen:
            shown = self.events.screen_messages(2, SHOWN)
            assert shown is not None and self.send(shown) is None  # CG gives no reply to it
        self.send(msg("decision_request", seq=2, kind="replace"))
        self.rows(2, TURN2, 3)
        self.send(msg("decision_request", seq=3, kind="turn"))
        return self


def test_crit_and_a_stage_set_take_no_anomaly_and_screen_messages_leave_the_battle_as_without() -> None:
    plain, shown = Fed().play(screen=False), Fed().play(screen=True)
    for fed in (plain, shown):
        assert fed.session.anomalies == [], fed.session.anomalies
        assert all(r is None or "error" not in r for r in fed.replies)
    sent = [e for e in shown.events.events if e["k"] in ("crit", "boost")]
    assert sent == [{"k": "crit"}, {"k": "boost", "side": "opp", "mon": "glimmora", "stats": ["atk"], "to": 6},
                    {"k": "crit"}]  # fmt: skip
    assert shown.views[1]["opp"][0]["boosts"]["atk"] == 6  # the stage set by the Belly Drum row
    replace = {r["seq"]: r for r in shown.replies if r and "seq" in r}[2]
    assert replace["notes"]["screen_messages"] == len(SHOWN)  # every event taken by the copy
    assert "screen_messages" not in {r["seq"]: r for r in plain.replies if r and "seq" in r}[2]["notes"]
    lead = TEAM.members[PICKS[0]].species.lower()
    at_replace = {m["species"]: m for m in shown.views[2]["own"]}[lead]
    assert at_replace["fainted"] and not {m["species"]: m for m in plain.views[2]["own"]}[lead]["fainted"]
    assert shown.views[3] == plain.views[3]  # the turn's rows came: the Battle is the one built without it
    assert shown.events.events == plain.events.events  # nothing of it entered pcsa's event list


# Whole battles ----------------------------------------------------------------------------------------------
class Viewed(Watched):
    """CG's Session watched (real_session.Watched), with the Battle at each request as pcsa.cg.view gives it."""

    views: ClassVar[list[list[dict]]] = []

    def __init__(self, **kw) -> None:
        super().__init__(**kw)
        self.seen_views: list[dict] = []
        Viewed.views.append(self.seen_views)

    def handle(self, message):
        reply = super().handle(message)
        if isinstance(message, dict) and message.get("type") == "decision_request":
            self.seen_views.append(view(self.battle))
        return reply


VIEWED = f"{__name__}:Viewed"
WATCHED_ENTRY = "tests.cg.real_session:Watched"


class Rig:
    """The real CG (in process, watched, or as `python -m champions_gym.live`) or the fake one, playing test_real_cg's
    scripted battle with a crit and a Belly Drum row in turn 1 and the battle messages of turn 2 read before the
    replacement."""

    def __init__(self, cg: str, mid_turn: bool, tmp_path: Path) -> None:
        Watched.records.clear()
        Viewed.views.clear()
        fresh_fake()
        config = load_config(repo_root() / "config" / "agent.yaml", environ={})
        self.cg, self.tmp, self.clock = cg, tmp_path, FakeClock(1000.0)
        self.cg_logs = tmp_path / "cg-live"
        self.script = Script((0, 1, 2) if cg == "fake" else tower_picks())  # the fake picks the first three
        lead = self.script.lead.name
        start, turn1, turn2 = self.script.visits[2][1][:2], self.script.visits[2][1][2:], self.script.visits[2][2]
        turn1 = [*turn1[:2], "A critical hit!", *turn1[2:], "The opposing Glimmora cut its own HP and maximized its Attack!"]
        turn2 = [*turn2[:2], "A critical hit!", *turn2[2:]]
        self.visits = [{1: start}, {1: start + turn1}, {1: start + turn1, 2: turn2}]
        self.shown = ["The opposing Glimmora used Earth Power!", "A critical hit!", f"{lead} fainted!"]
        if cg == "fake":
            settings = {"transport": "inprocess", "entry": ENTRY}
        elif cg == "subprocess":
            command = [sys.executable, "-m", "champions_gym.live", "--log-dir", str(self.cg_logs)]
            settings = {"transport": "subprocess", "command": command}
        else:
            settings = {"transport": "inprocess", "entry": VIEWED, "player": "tower",
                        "args": {"log_dir": str(self.cg_logs)}}  # fmt: skip
        cgc = cg_config(**settings, timeout_s=6.0, mid_turn_events=mid_turn)
        self.config: Config = config.model_copy(update={"agent": config.agent.model_copy(update={"cg": cgc})})
        self.player = CGPlayer(self.config, clock=self.clock, run_dir=tmp_path / "run")

    def play(self, monkeypatch):
        real_forced, shown = TurnPipeline.forced, self.shown

        def forced(pipeline, b, obs, previous_forced):
            """The battle messages the reader took off the stream since our last action."""
            if not pipeline.midturn.messages:
                pipeline.midturn.messages.extend(Message(pipeline.clock.now(), t, 0.99) for t in shown)
            return real_forced(pipeline, b, obs, previous_forced)

        monkeypatch.setattr(TurnPipeline, "forced", forced)
        try:
            return run_battles(self.config, self.script.steps(), self.tmp, monkeypatch, player=self.player,  # type: ignore[arg-type]
                               clock=self.clock, visits=self.visits)  # fmt: skip
        finally:
            self.player.close()

    def problems(self) -> list:
        if self.cg == "fake":
            return [p for cg in FakeCG.instances for p in cg.problems]
        return [a for record in Watched.records for a in record["anomalies"]]


def screen_sent(played, cg: int | None = None) -> list[tuple[int, dict]]:
    """(position, message) of each screen_messages sent."""
    return [(i, m) for i, m in enumerate(lines(played, "sent", cg)) if m["type"] == "screen_messages"]


def last_cg(played) -> int:
    """The last CG start's number: what it got is the whole battle."""
    path = played.recorder.dir / "battle-1" / "cg-messages.jsonl"
    return max(json.loads(x)["cg"] for x in path.read_text(encoding="utf-8").splitlines())


def check_battle(rig: Rig, played, mid_turn: bool) -> None:
    assert played.ending == "completed" and played.state.outcomes == ["win"]
    assert [r for r in lines(played, "received") if "error" in r] == []
    assert rig.problems() == []  # no fake-CG problem; no anomaly in CG (crit, boost with `to`, screen_messages)
    records = played.records()
    assert [r["kind"] for r in records] == ["action", "action", "forced", "action"]
    assert all(r["degrade"] == "player" for r in records)
    replace_record, sent = records[2], lines(played, "sent", last_cg(played))
    events = [e for m in sent if m["type"] == "events" for e in m["events"]]
    assert sum(e["k"] == "faint" for e in events) == 1 and sum(e["k"] == "crit" for e in events) == 2
    assert {"k": "boost", "side": "opp", "mon": "glimmora", "stats": ["atk"], "to": 6} in events
    shown = screen_sent(played, last_cg(played))
    if not mid_turn:
        assert shown == [] and "screen_messages" not in replace_record["live"]
        assert "screen_messages" not in replace_record["notes"]["cg"]
        return
    assert len(shown) == 1
    at, message = shown[0]
    lead = rig.script.lead.species.lower()
    assert message == {"v": VERSION, "battle": played.ends[0][0], "type": "screen_messages", "turn": 2, "events": [
        {"k": "move", "side": "opp", "mon": "glimmora", "move": "earthpower"}, {"k": "crit"},
        {"k": "faint", "side": "own", "mon": lead}]}  # fmt: skip
    following = sent[at + 1]
    assert following["type"] == "decision_request" and following["kind"] == "replace"
    assert replace_record["live"]["screen_messages"] == message
    assert replace_record["live"]["decision_request"]["seq"] == following["seq"]
    assert replace_record["notes"]["cg"]["screen_messages"] == 3
    assert not any(e.get("side") == "own" and e["k"] == "faint" for e in replace_record["events"])


@pytest.mark.parametrize(
    ("cg", "mid_turn"),
    [("fake", True), ("fake", False), ("inprocess", True), ("inprocess", False), ("subprocess", True)],
)
def test_a_battle_with_messages_read_before_the_replacement(cg: str, mid_turn: bool, tmp_path: Path,
                                                            monkeypatch) -> None:  # fmt: skip
    rig = Rig(cg, mid_turn, tmp_path)
    check_battle(rig, rig.play(monkeypatch), mid_turn)


def test_with_and_without_the_screen_messages_cg_holds_the_same_battle_once_the_rows_came(tmp_path: Path,
                                                                                         monkeypatch) -> None:  # fmt: skip
    finals = []
    for mid_turn in (True, False):
        rig = Rig("inprocess", mid_turn, tmp_path / str(mid_turn))
        check_battle(rig, rig.play(monkeypatch), mid_turn)
        (views,) = Viewed.views
        finals.append(views[-1])
        lead = rig.script.lead.species.lower()
        assert {m["species"]: m for m in views[2]["own"]}[lead]["fainted"] is mid_turn  # the copy at the replacement
    assert finals[0] == finals[1]


def test_a_cg_restarted_after_the_replacement_gets_the_screen_messages_again_in_their_place(tmp_path: Path,
                                                                                          monkeypatch) -> None:  # fmt: skip
    rig = Rig("inprocess", True, tmp_path)
    real = rig.player.transport.exchange

    def exchange(messages, *args):
        if any(m.get("seq") == 3 for m in messages) and not getattr(exchange, "failed", False):
            exchange.failed = True  # type: ignore[attr-defined]
            raise TransportFailed("lost")
        return real(messages, *args)

    rig.player.transport.exchange = exchange  # type: ignore[method-assign]
    played = rig.play(monkeypatch)
    check_battle(rig, played, True)
    assert rig.player.restarts == 1 and len(Viewed.views) == 2
    first, second = lines(played, "sent", cg=1), lines(played, "sent", cg=2)
    (at, message), = screen_sent(played, cg=2)
    assert second[at + 1]["seq"] == 2 and second[at + 1]["replay"] is True
    assert message == next(m for m in first if m["type"] == "screen_messages")
    kinds = lambda sent: [(m["type"], m.get("seq")) for m in sent if m["type"] != "events"]  # noqa: E731
    assert kinds(second)[: len(kinds(first))] == kinds(first)  # the same messages in the same places
    answers = {r["seq"]: r for r in lines(played, "received", cg=2) if "seq" in r}
    assert answers[2]["notes"]["replayed"] and answers[2]["notes"]["screen_messages"] == 3
    first_views, second_views = Viewed.views
    assert len(first_views) == 3 and first_views[2]["kind"] == "replace"  # the first CG was lost at seq 3
    rebuilt = {**second_views[2], "kind": "replace"}  # a replayed request is closed once answered
    assert rebuilt == first_views[2]  # the replacement's copy, rebuilt the same


# The fake CG and the start-up check ------------------------------------------------------------------------------
def test_the_fake_cg_takes_what_cg_0_10_takes() -> None:
    from tests.cg.helpers import START, TURN1

    fresh_fake()
    fake, tag = FakeCG(), START["battle"]
    faint = {"k": "faint", "side": "own", "mon": "gholdengo"}

    def send(type_: str, **fields) -> dict:
        return fake.handle({"v": VERSION, "battle": tag, "type": type_, **fields}) or {}

    fake.handle(START)  # a recorded 0.7 battle_start is still read
    send("preview_request")
    send("events", events=list(TURN1))
    send("decision_request", seq=0, kind="turn")
    assert send("screen_messages", turn=1, events=[{"k": "crit"}, faint]) == {}  # no reply
    reply = send("decision_request", seq=1, kind="replace")
    assert reply["notes"]["screen_messages"] == 2 and reply["order"]["mon"] != "gholdengo"
    assert fake.problems == []
    send("screen_messages", turn=2, events=[faint])  # not the battle's turn
    send("screen_messages", turn=1, events=[faint])
    send("decision_request", seq=2, kind="turn", retry=True)  # it was not before a replacement
    fake.handle({**START, "v": "0.1", "battle": "other"})
    assert fake.problems == ["screen_messages:order:screen_messages for turn 2 at turn 1",
                             "decision_request:order:screen_messages before a turn request", "battle_start:v"]  # fmt: skip
    assert (fake.handle({"type": "status"}) or {})["status"]["contract"] == VERSION


def test_cg_must_read_the_contract_version_pcsa_sends() -> None:
    from pcsa.cg.adapter import contract_problems

    assert contract_problems({"status": {"contract": VERSION}}) == []
    assert contract_problems({"status": {"contract": "0.11"}}) == []
    assert contract_problems({"status": {"player": "fake"}}) == []  # a stand-in names none
    assert contract_problems({"status": {"contract": "0.9"}}) == [f"CG speaks LIVE contract 0.9, older than pcsa's {VERSION}"]


def test_a_listed_move_cg_bars_comes_back_in_the_answers_notes() -> None:
    """A Choice Scarf Gholdengo after Make It Rain: the move list shows all four, CG takes the three others as
    expected (no anomaly) and names them in notes.screen_offer_barred, which the decision record keeps as notes.cg."""
    from pcsa.decide.api import MoveOffer, Offer, SwitchOffer
    from tests.cg.helpers import GHOLDENGO_ROWS, TURN1, TURN2, entry, request

    read_rows = Offer(tuple(MoveOffer(k, m) for k, m in enumerate(GHOLDENGO_ROWS)), True,
                      (SwitchOffer("Garchomp"), SwitchOffer("Golisopod")), None)  # fmt: skip
    player = CGPlayer(cg_config(transport="inprocess", entry=WATCHED_ENTRY, player="tower", timeout_s=6.0))
    Watched.records.clear()
    try:
        r0 = request(0, TURN1, offer=read_rows)
        first = player.choose_move(r0)
        assert "screen_offer_barred" not in first.notes["cg"]
        r1 = request(1, TURN1 + TURN2, history=(entry(r0, played={"kind": "move", "move": "makeitrain"}),),
                     offer=read_rows)  # fmt: skip
        second = player.choose_move(r1)
    finally:
        player.close()
    assert r1.live is not None and r1.live["screen_offer"] == {"moves": list(GHOLDENGO_ROWS)}
    barred = second.notes["cg"]["screen_offer_barred"]
    assert barred == [{"move": m, "by": "choice"} for m in GHOLDENGO_ROWS[1:]]
    assert [a for record in Watched.records for a in record["anomalies"]] == []

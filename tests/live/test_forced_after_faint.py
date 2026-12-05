"""Party rows read right after one of ours fainted are the forced replacement, Back or not (run
20261204-180742-run frame 00546: Greninja fainted, the replacement screen showed Back, read as the party menu, Back
tapped); a faint our last replacement already answered, or theirs, does not count."""

from __future__ import annotations

from types import SimpleNamespace

from pcsa.common.types import Observation, Screen
from pcsa.live.midturn import Message, own_faint_since
from pcsa.live.session import Session
from pcsa.phone.ocr import REFERENCE
from pcsa.run.battle_state import BattleRecord


class Reader:
    def __init__(self, *texts: tuple[float, str]) -> None:
        self.messages = [Message(at, text, 0.97) for at, text in texts]

    def since(self, at: float) -> list[Message]:
        return [m for m in self.messages if m.at > at]


def party(no_back: bool = False) -> Observation:
    return Observation(Screen.PARTY, REFERENCE, frozenset(), {"no_back": no_back}, "party rows", ())


def session(reader: Reader, submitted_at: float = 10.0, forced_at: float = float("-inf")) -> SimpleNamespace:
    b = SimpleNamespace(forced_at=forced_at)  # the BattleRecord field the check reads
    assert BattleRecord.__dataclass_fields__["forced_at"].default == float("-inf")
    return SimpleNamespace(turns=SimpleNamespace(midturn=reader, submitted_at=submitted_at), battle=b, previous=None)


def forced(s: SimpleNamespace, obs: Observation) -> bool:
    return Session.persistent_party_without_back(s, obs)  # type: ignore[arg-type]


def test_own_faint_is_ours_only() -> None:
    reader = Reader((11.0, "Greninja fainted!"), (12.0, "The opposing Scovillain fainted!"))
    assert own_faint_since(reader, 10.0) and not own_faint_since(reader, 11.5) and not own_faint_since(None, 0.0)


def test_party_rows_after_our_faint_are_forced_even_with_back() -> None:
    assert forced(session(Reader((11.0, "Greninja fainted!"))), party(no_back=False))


def test_their_faint_or_an_answered_one_leaves_the_party_menu_alone() -> None:
    assert not forced(session(Reader((11.0, "The opposing Scovillain fainted!"))), party())
    assert not forced(session(Reader((11.0, "Greninja fainted!")), forced_at=12.0), party())  # already replaced
    assert not forced(session(Reader((9.0, "Greninja fainted!"))), party())  # before our last action
    assert not forced(session(Reader()), Observation(Screen.ACTION, REFERENCE, frozenset(), {}, "action", ()))

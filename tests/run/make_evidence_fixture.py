"""Writes tests/fixtures/watch_evidence/replies.json: real `notes.search` of lookahead with pcsa's network as its
scorer that show the evidence checks (Champions Gym LIVE.md "Search notes" 0.10).

The recorded live battle of the other fixtures has no speed repair and no dropped fact, so these come from a
simulation: lookahead ("lookahead@worlds=5,blend=0.8,rules=1,onemega=1,rowsfirst=1": play_games delivers the rows
first) with the brings and the scorer of make_scorer_fixture.py (their builds CG's own pool; the committed file
was written with pcsa's former builds file), against tower, seed 4411, in up to 200 games until it has:
- `repair`: two consecutive searches of one battle in which a world keeps its `c<three>-d<draw>` and its `-s`
  suffix changes (a new repair), the later one with a repaired member;
- `dropped`: a search with a member whose `dropped` is not empty.
Each search is kept whole. Run from the repo root (about a minute and a half):
.venv/Scripts/python.exe -m tests.run.make_evidence_fixture
"""

from __future__ import annotations

import json
import re

from champions_gym.live import load_player
from champions_gym.player import Player
from champions_gym.runner import play_games

from tests.run.make_scorer_fixture import ARGS, REPO, absolute

TARGET = REPO / "tests" / "fixtures" / "watch_evidence" / "replies.json"
PLAYER = "lookahead@worlds=5,blend=0.8,rules=1,onemega=1,rowsfirst=1"
SEED, GAMES, BATCH = 4411, 200, 8
WORLD_ID = re.compile(r"^(c\d+-d\d+)-r\d+(?:-s([0-9a-f]+))?$")


def _members(search: dict) -> list[dict]:
    return [m for w in search.get("worlds") or [] for m in w.get("three") or []]


def _resuffixed(before: dict, after: dict) -> bool:
    """A world kept on its c<three>-d<draw> part whose -s suffix changed, with a repaired member."""
    old = {m.group(1): m.group(2) for w in before.get("worlds") or [] if (m := WORLD_ID.match(w["id"]))}
    for world in after.get("worlds") or []:
        found = WORLD_ID.match(world["id"])
        changed = found and found.group(2) and old.get(found.group(1)) not in (None, found.group(2))
        if changed and any(m.get("repaired") for m in world["three"]):
            return True
    return False


class Finder(Player):
    """The scorer player, keeping each battle's last search until both cases are found (then it plays on fast)."""

    def __init__(self) -> None:
        self.inner = load_player(PLAYER, absolute(ARGS), seed=7)
        self.last: dict[int, tuple[int, dict | None]] = {}
        self.found: dict[str, object] = {}

    def teampreview(self, battle):
        return self.inner.teampreview(battle)

    def choose_move(self, battle):
        if len(self.found) == 2:  # noqa: PLR2004
            return battle.legal_actions()[0]
        action = self.inner.choose_move(battle)
        search = self.inner.search_notes() or {}
        decision, before = self.last.get(battle.game, (-1, None))
        later = before is not None and battle.decision > decision
        if later and "repair" not in self.found and _resuffixed(before, search):  # type: ignore[arg-type]
            self.found["repair"] = [before, search]
        if "dropped" not in self.found and any(m.get("dropped") for m in _members(search)):
            self.found["dropped"] = search
        self.last[battle.game] = (battle.decision, search or None)
        return action


def main() -> None:
    finder = Finder()
    play_games(finder, "tower", GAMES, seed=SEED, batch=BATCH)
    missing = {"repair", "dropped"} - set(finder.found)
    if missing:
        raise SystemExit(f"not found in {GAMES} games: {sorted(missing)}")
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    out = {"producer": "tests/run/make_evidence_fixture.py", "player": PLAYER, "seed": SEED, **finder.found}
    TARGET.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8",
                      newline="\n")  # fmt: skip


if __name__ == "__main__":
    main()

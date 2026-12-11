"""Writes tests/fixtures/watch_scorer_run: battle 1 of tests/fixtures/watch_run answered again by CG's lookahead with
pcsa's network as its scorer.

As make_search_fixture.py, with the player "lookahead@worlds=5,blend=0.8,rules=1,onemega=1", the brings of
assets/sets/ (their builds are CG's own pool) and the scorer pcsa.network.scorer:Scorer on
assets/models/phase-b-w16-iter-00100.pt (cpu). A live Session plays rows-last, so the name has no `rowsfirst`. Each
reply's `notes.search` then holds the pair values, the blended scores, the worlds' reply odds and root values, the
`scorer` block and the evidence checks' `reasons` and `dropped` (contracts/SCORER.md section 9 and LIVE.md "Search
notes" of Champions Gym). The files' absolute paths in the player's name are written relative to the repo. Decision
0 is a turn with 10 worlds, decision 1 a replace request, decision 3 a rule-closed action, decisions 4 to 6 builds
excluded by reveals (worlds redrawn); team_preview.json holds the preview reply (unchanged by a scorer). This battle
has no speed repair and no dropped fact: tests/run/make_evidence_fixture.py keeps simulated replies that do. The
committed fixture was written while pcsa still passed a builds file (assets/sets/lookahead_builds.json, since
removed); written again, its worlds come from CG's pool and the decisions above may differ.
Run from the repo root: .venv/Scripts/python.exe -m tests.run.make_scorer_fixture
"""

from __future__ import annotations

from champions_gym.live import load_player

from tests.run.make_search_fixture import REPO, replies, write

TARGET = REPO / "tests" / "fixtures" / "watch_scorer_run"
PLAYER = "lookahead@worlds=5,blend=0.8,rules=1,onemega=1"
ARGS = {
    "brings": "assets/sets/lookahead_brings.json",
    "scorer": "pcsa.network.scorer:Scorer",
    "scorer_args": {"checkpoint": "assets/models/phase-b-w16-iter-00100.pt", "device": "cpu", "threads": 4},
}


def path(relative: str) -> str:
    return (REPO / relative).as_posix()


def absolute(args: dict) -> dict:
    """The player's args with each file path absolute (forward slashes), as pcsa's start-up gives them."""
    scorer = {**args["scorer_args"], "checkpoint": path(args["scorer_args"]["checkpoint"])}
    return {**args, "brings": path(args["brings"]), "scorer_args": scorer}


def main() -> None:
    preview, orders = replies(load_player(PLAYER, absolute(ARGS)))
    root = f"{REPO.as_posix()}/"
    for reply in orders:
        reply["notes"]["player"] = str(reply["notes"].get("player") or "").replace(root, "")
    write(TARGET, preview, orders, "tests/run/make_scorer_fixture.py", {"player": PLAYER, "player_args": ARGS})


if __name__ == "__main__":
    main()

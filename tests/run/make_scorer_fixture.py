"""Writes tests/fixtures/watch_scorer_run: battle 1 of tests/fixtures/watch_run answered again by CG's lookahead with
pcsa's network as its scorer (phase-b-w16-iter-00100.pt on the CPU), as make_search_fixture.py does. A live Session
plays rows-last, so the player name has no `rowsfirst`; file paths in it are written relative to the repo.
The committed fixture was written with a builds file pcsa no longer passes: written again, its worlds come from CG's
pool and the decisions the tests name may differ.
Run from the repo root: .venv/Scripts/python.exe -m tests.run.make_scorer_fixture"""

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

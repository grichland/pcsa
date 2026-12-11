"""CG's live session with the Battle in each reply: a drop-in for `python -m champions_gym.live`.

    python -m pcsa.cg.serve --player lookahead [--seed N] [--log-dir D] [--player-args JSON]

Same flags, except that --player is required (CG's defaults to tower), and the same protocol: one JSON message per
line on stdin, exactly one line per input line on stdout (the reply, or `null`), flushed per line; nothing else on
stdout; diagnostics on stderr; exit code 2 when it cannot start.

The player is built here (a built-in name or "module:attr" as CG's Session builds it; lookahead with a scorer is
such a Player object) and a Player object is wrapped in a Proxy that keeps the Battle it was asked about and
forwards every hook. To each picks or order reply this adds `notes.view`: that Battle (pcsa/cg/view.py), for
built-in players too. It is plain JSON and display only: a failure while adding it leaves CG's reply as it was, is
written to stderr and counted (`status.serve.failures`); the reply's own keys are never changed.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from pcsa.cg.view import view

try:
    from champions_gym import live as _live
except ImportError as error:  # reported by main(); the module stays importable
    _live, CG_MISSING = None, f"{type(error).__name__}: {error}"
else:
    CG_MISSING = None

live: Any = _live
TORCH_HINT = "lookahead's scorer (pcsa.network.scorer) needs torch: uv sync --inexact --extra torch"
CG_HINT = ("Champions Gym (champions_gym) is not installed: it is a pcsa dependency on Windows x64 with Python 3.12 "
           "(uv sync); there is no wheel for other systems")  # fmt: skip


def _say(text: str) -> None:
    try:
        sys.stderr.write(f"pcsa.cg.serve: {text}\n")
        sys.stderr.flush()
    except (OSError, ValueError):
        pass


class Proxy:
    """The player as CG's Session sees it: every attribute and hook forwarded; `battle` is the Battle of the last
    request it was asked to decide."""

    def __init__(self, player: Any) -> None:
        self.player = player
        self.name = str(getattr(player, "name", None) or type(player).__name__)
        self.battle: Any = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.player, name)

    def teampreview(self, battle: Any) -> Any:
        self.battle = battle
        return self.player.teampreview(battle)

    def choose_move(self, battle: Any) -> Any:
        self.battle = battle
        choose = getattr(self.player, "choose_move", None) or self.player.choose
        return choose(battle)

    def status(self) -> Any:
        found = getattr(self.player, "status", None)
        return found() if callable(found) else None


def builtin_battle(session: Any) -> Any:
    """The Battle a built-in player is about to be asked about; None when CG's internals are not as expected.
    Relies on two CG Session internals: `_builtin` (the built-in player's name) and `_core.battle()` (the
    LiveCore's Battle at the open request)."""
    try:
        return session._core.battle() if session._builtin is not None else None
    except Exception as error:
        _say(f"no Battle for the built-in player ({type(error).__name__}: {error})")
        return None


_SessionBase: Any = live.Session if live is not None else object


class ServeSession(_SessionBase):
    """CG's Session that also keeps the Battle a built-in player is asked about (`captured`), only when
    `capture_builtin` is set (never for a Player object, whose Battle the Proxy keeps)."""

    captured: Any = None
    capture_builtin = False

    def _ask(self, seq: int, kind: int) -> str:
        if self.capture_builtin:
            self.captured = builtin_battle(self)
        return super()._ask(seq, kind)  # type: ignore[misc]


class Server:
    """One Session; `handle(message)` is the Session's reply with `view` added. Never raises."""

    def __init__(self, player: Any, seed: int = 0, log_dir: str | None = None) -> None:
        self.proxy = None if isinstance(player, str) else Proxy(player)
        self.session = ServeSession(player=self.proxy or player, seed=seed, log_dir=log_dir)
        self.session.capture_builtin = self.proxy is None
        self.failures = 0
        self.last_failure: str | None = None

    def _failed(self, what: str, error: BaseException) -> None:
        self.failures += 1
        self.last_failure = f"{what}: {type(error).__name__}: {error}"
        _say(f"{self.last_failure} (reply sent without it)")

    def handle(self, message: Any) -> dict | None:
        self.session.captured = None
        if self.proxy is not None:
            self.proxy.battle = None
        reply = self.session.handle(message)  # CG's Session never raises
        try:
            self._add(reply)
        except Exception as error:
            self._failed("adding view", error)
        return reply

    def _add(self, reply: Any) -> None:
        """`view` into the reply's notes, only when it was made without an error."""
        if not isinstance(reply, dict) or "error" in reply:
            return
        if "status" in reply and isinstance(reply["status"], dict):
            reply["status"]["serve"] = {"failures": self.failures, "last": self.last_failure}
            return
        if not ("order" in reply or "picks" in reply):
            return
        battle = self.proxy.battle if self.proxy is not None else self.session.captured
        if battle is None:
            return  # answered without asking: no Battle of a decision
        try:
            value = view(battle)
            json.dumps(value, allow_nan=False)
        except Exception as error:
            self._failed("view", error)
            return
        notes = reply.get("notes")
        if not isinstance(notes, dict):
            notes = reply["notes"] = {}
        notes["view"] = value


def reply_line(server: Server, line: str) -> str:
    """The output line for one input line, whatever happens: the reply, else the reply without our additions,
    else an error reply."""
    try:
        reply = server.handle(line) if line.strip() else {"error": "empty line"}
    except Exception as error:  # Server.handle guards itself; this is the last line of defence
        server._failed("handle", error)
        return json.dumps({"error": f"pcsa.cg.serve: {type(error).__name__}: {error}"})
    try:
        return json.dumps(reply, ensure_ascii=False)
    except (TypeError, ValueError) as error:
        server._failed("writing the reply", error)
    notes = reply.get("notes") if isinstance(reply, dict) else None
    if isinstance(notes, dict):
        notes.pop("view", None)
    try:
        return json.dumps(reply, ensure_ascii=False)
    except (TypeError, ValueError) as error:
        return json.dumps({"error": f"pcsa.cg.serve: reply not JSON: {error}"})


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m pcsa.cg.serve", description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--player", required=True, help="a built-in player's name, or module:Class (or module:factory)")
    ap.add_argument("--player-args", default=None, help="JSON object of keyword arguments for module:Class")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-dir", default=None)
    return ap


def start(a: argparse.Namespace) -> Server | None:
    """The Server, or None after a stderr line saying why it cannot start."""
    if live is None:
        _say(f"{CG_HINT} ({CG_MISSING})")
        return None
    try:
        player = live.load_player(a.player, json.loads(a.player_args) if a.player_args else None)
        return Server(player, seed=a.seed, log_dir=a.log_dir)
    except ModuleNotFoundError as error:
        _say(TORCH_HINT if error.name == "torch" else f"{error}")
    except Exception as error:
        _say(f"{error}")
    return None


def main(argv: list[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    server = start(a)
    if server is None:
        return 2
    _say(f"player {server.session.player_name}, seed {a.seed}, log {a.log_dir}")
    stdin = open(sys.stdin.fileno(), encoding="utf-8", errors="replace", newline=None, closefd=False)  # noqa: SIM115
    stdout = open(sys.stdout.fileno(), "w", encoding="utf-8", newline="\n", closefd=False)  # noqa: SIM115
    with server.session:
        for line in stdin:
            stdout.write(reply_line(server, line.rstrip("\r\n")) + "\n")
            stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())

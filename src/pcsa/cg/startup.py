"""Making CG for a run: the player's arguments resolved, its log_dir in the run folder, and the start-up check.

Lookahead with a scorer must report no scorer errors, no fallback answers and the configured checkpoint as its
model_id; anything else stops the run before a battle.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from pcsa.common.config import CGConfig
from pcsa.common.errors import ConfigError
from pcsa.common.paths import repo_root

LOOKAHEAD = "lookahead"  # CG's built-in search; its player_args builds and brings are file paths
LOOKAHEAD_FILES = ("builds", "brings")
SCORER_ARGS = "scorer_args"  # lookahead's scorer's keyword arguments; its checkpoint is a file path
MAX_HISTORY = 15  # the scorer's network reads 16 decisions: at most 15 earlier requests
STATUS = {"type": "status"}
PYTHON = "{python}"  # in cg.command: the interpreter running pcsa


def with_scorer(cfg: CGConfig) -> bool:
    """The player is lookahead with a scorer in player_args."""
    return (cfg.player or "").split("@")[0] == LOOKAHEAD and bool((cfg.player_args or {}).get("scorer"))


MAX_SCORER_DEPTH = 4  # SCORER.md 0.4: a scorer searches 1 to 4 turns


def _depth_ok(text: str) -> bool:
    """The option text is a whole number CG reads as 1 to MAX_SCORER_DEPTH ("3", "03", "+3")."""
    digits = text.removeprefix("+")
    return text.isascii() and digits.isdigit() and 1 <= int(digits) <= MAX_SCORER_DEPTH


def _check_scorer(cfg: CGConfig) -> None:
    """ConfigError for what CG would refuse later or less clearly: a stated depth outside 1..MAX_SCORER_DEPTH and a
    scorer_args.history that is not an integer from 1 to MAX_HISTORY (null: the scorer's default)."""
    options = [o.partition("=") for o in (cfg.player or "").partition("@")[2].split(",")]
    depths = [value.strip() for key, _, value in options if key.strip().lower() == "depth"]
    bad = next((depth for depth in depths if not _depth_ok(depth)), None)
    if bad is not None:
        raise ConfigError(
            f"cg.player: lookahead with a scorer searches 1 to {MAX_SCORER_DEPTH} turns, depth={bad} is refused"
        )
    scorer_args = (cfg.player_args or {}).get(SCORER_ARGS)
    history = scorer_args.get("history") if isinstance(scorer_args, dict) else None
    whole = isinstance(history, int) and not isinstance(history, bool)
    if history is not None and not (whole and 1 <= history <= MAX_HISTORY):
        key = f"cg.player_args.{SCORER_ARGS}.history"
        raise ConfigError(f"{key}: {history!r} is not an integer from 1 to {MAX_HISTORY}")


def _from_repo(path: str) -> str:
    return str(Path(path) if Path(path).is_absolute() else (repo_root() / path).resolve())


def _lookahead_file(key: str, path: str) -> str:
    """A lookahead file in player_args (`key` its dotted name there), absolute with forward slashes (CG puts builds
    and brings in the player's name); ConfigError when it is missing."""
    found = Path(_from_repo(path))
    if not found.is_file():
        raise ConfigError(f"cg.player_args.{key}: no file {found.as_posix()}")
    return found.as_posix()


def resolved(cfg: CGConfig) -> CGConfig:
    """The config as CG is made from it: `{python}` in cg.command is this interpreter and the lookahead player's
    relative files (builds, brings, its scorer's checkpoint) are taken from the repo root. Lookahead with a scorer
    is checked first (`_check_scorer`)."""
    if with_scorer(cfg):
        _check_scorer(cfg)
    args = dict(cfg.player_args or {})
    if (cfg.player or "").split("@")[0] == LOOKAHEAD:
        for key in LOOKAHEAD_FILES:
            if isinstance(args.get(key), str):
                args[key] = _lookahead_file(key, args[key])
        scorer = args.get(SCORER_ARGS)
        if isinstance(scorer, dict) and isinstance(scorer.get("checkpoint"), str):
            path = _lookahead_file(f"{SCORER_ARGS}.checkpoint", scorer["checkpoint"])
            args[SCORER_ARGS] = {**scorer, "checkpoint": path}
    command = [sys.executable if part == PYTHON else part for part in cfg.command] if cfg.command else None
    return cfg.model_copy(update={"command": command, "player_args": args or cfg.player_args})


def with_log_dir(cfg: CGConfig, folder: Path) -> CGConfig:
    """The config with CG's log_dir set to `folder`."""
    if cfg.transport == "inprocess":
        return cfg.model_copy(update={"args": {**cfg.args, "log_dir": str(folder)}})
    command = list(cfg.command or [])
    at = command.index("--log-dir") if "--log-dir" in command[:-1] else None
    if at is None:
        command += ["--log-dir", str(folder)]
    else:
        command[at + 1] = str(folder)
    return cfg.model_copy(update={"command": command})


def session_args(cfg: CGConfig) -> dict:
    """The in-process Session's keyword arguments: cg.args with the player."""
    out = dict(cfg.args)
    if cfg.player:
        out["player"] = cfg.player
    if cfg.player_args:
        out["player_args"] = cfg.player_args
    return out


def command_line(cfg: CGConfig) -> list[str]:
    """The subprocess's argv: cg.command with the player."""
    out = list(cfg.command or [])
    if cfg.player:
        out += ["--player", cfg.player]
    if cfg.player_args:
        out += ["--player-args", json.dumps(cfg.player_args)]
    if cfg.playouts is not None:
        out += ["--playouts", json.dumps(cfg.playouts)]
    return out


def _same_file(a: Any, b: str) -> bool:
    if not isinstance(a, str):
        return False
    a, b = (os.path.normcase(os.path.abspath(p.replace("\\", "/"))) for p in (a, b))  # either separator, any OS
    return a == b


def status_problems(reply: Any, cfg: CGConfig) -> list[str]:
    """Why CG's answer to {"type":"status"} does not allow a battle; [] when it does."""
    status = reply.get("status") if isinstance(reply, dict) else None
    if not isinstance(status, dict):
        return [f"no status answer: {reply}"]
    return scorer_problems(status.get("player_status"), cfg) if with_scorer(cfg) else []


def scorer_problems(found: Any, cfg: CGConfig) -> list[str]:
    """Lookahead's player_status with a scorer (SCORER.md section 9): present, `scorer_errors` and `fallback`
    0 (a status without either count is refused too), and, when scorer_args names a checkpoint, the scorer's info
    naming it as its model_id; a scorer configured without a checkpoint has no model_id checked."""
    if not isinstance(found, dict):
        return [f"player_status is {found}: lookahead's scorer is not in place"]
    out = [f"{key} is {found.get(key)}" for key in ("scorer_errors", "fallback") if found.get(key) != 0]
    scorer_args = (cfg.player_args or {}).get(SCORER_ARGS)
    wanted = scorer_args.get("checkpoint") if isinstance(scorer_args, dict) else None
    info = found.get("info")
    model = info.get("model_id") if isinstance(info, dict) else None
    if isinstance(wanted, str) and not _same_file(model, wanted):
        out.append(f"the scorer's model_id {model} is not the configured {wanted}")
    return out


def stderr_tail(path: Path | None, lines: int = 12) -> str:
    """The end of the subprocess's stderr, for a clear start-up error."""
    if path is None or not path.is_file():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
    return "\n".join(text[-lines:])

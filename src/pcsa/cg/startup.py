"""Making CG for a run: the player's arguments resolved, its log_dir in the run folder, and the start-up status
check.

The neural player (`champions_gym.neural:load`) must report a clean contract check, no fallback hand-over and the
configured checkpoint in `status.player_status`; anything else stops the run before a battle. Lookahead with a scorer
must report its player_status with no scorer errors, no fallback answers and the configured scorer checkpoint as the
scorer's model_id.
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

NEURAL = "champions_gym.neural:load"
LOOKAHEAD = "lookahead"  # CG's built-in search; its player_args builds and brings are file paths
LOOKAHEAD_FILES = ("builds", "brings")
SCORER_ARGS = "scorer_args"  # lookahead's scorer's keyword arguments; its checkpoint is a file path
MAX_HISTORY = 15  # the scorer's network reads 16 decisions: at most 15 earlier requests
STATUS = {"type": "status"}
PYTHON = "{python}"  # in cg.command: the interpreter running pcsa
SEARCH_SLOW_S, SEARCH_HARD_S = 1.0, 4.0  # over cg.search.ms: the shell's slow and hard limits


def expects_model(cfg: CGConfig) -> bool:
    return cfg.player == NEURAL


def checkpoint(cfg: CGConfig) -> str | None:
    return (cfg.player_args or {}).get("checkpoint")


def with_scorer(cfg: CGConfig) -> bool:
    """The player is lookahead with a scorer in player_args."""
    return (cfg.player or "").split("@")[0] == LOOKAHEAD and bool((cfg.player_args or {}).get("scorer"))


def _depth_one(text: str) -> bool:
    """The option text is a whole number CG reads as 1 ("1", "01", "+1")."""
    digits = text.removeprefix("+")
    return text.isascii() and digits.isdigit() and int(digits) == 1


def _check_scorer(cfg: CGConfig) -> None:
    """ConfigError for what CG would refuse later or less clearly: a stated depth other than 1 (a scorer searches
    one turn) and a scorer_args.history that is not an integer from 0 to MAX_HISTORY (null: the scorer's default)."""
    options = [o.partition("=") for o in (cfg.player or "").partition("@")[2].split(",")]
    depths = [value.strip() for key, _, value in options if key.strip().lower() == "depth"]
    bad = next((depth for depth in depths if not _depth_one(depth)), None)
    if bad is not None:
        raise ConfigError(f"cg.player: lookahead with a scorer searches one turn, depth={bad} is refused (depth 1)")
    scorer_args = (cfg.player_args or {}).get(SCORER_ARGS)
    history = scorer_args.get("history") if isinstance(scorer_args, dict) else None
    whole = isinstance(history, int) and not isinstance(history, bool)
    if history is not None and not (whole and 0 <= history <= MAX_HISTORY):
        key = f"cg.player_args.{SCORER_ARGS}.history"
        raise ConfigError(f"{key}: {history!r} is not an integer from 0 to {MAX_HISTORY}")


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
    """The config as CG is made from it: `{python}` in cg.command is this interpreter, a relative checkpoint and
    the lookahead player's relative files (builds, brings, its scorer's checkpoint) are taken from the repo root,
    and the neural player's policy_args carry cg.rules, cg.search, cg.choice, cg.value_calibration and
    cg.preview_search. Lookahead with a scorer is checked first (`_check_scorer`)."""
    if with_scorer(cfg):
        _check_scorer(cfg)
    args = dict(cfg.player_args or {})
    if isinstance(args.get("checkpoint"), str):
        args["checkpoint"] = _from_repo(args["checkpoint"])
    if (cfg.player or "").split("@")[0] == LOOKAHEAD:
        for key in LOOKAHEAD_FILES:
            if isinstance(args.get(key), str):
                args[key] = _lookahead_file(key, args[key])
        scorer = args.get(SCORER_ARGS)
        if isinstance(scorer, dict) and isinstance(scorer.get("checkpoint"), str):
            path = _lookahead_file(f"{SCORER_ARGS}.checkpoint", scorer["checkpoint"])
            args[SCORER_ARGS] = {**scorer, "checkpoint": path}
    if cfg.player == NEURAL:
        args["policy_args"] = {**(args.get("policy_args") or {}), **policy_settings(cfg)}
        seconds = max(cfg.search.ms / 1000.0 if cfg.search.enabled else 0.0, cfg.preview_search.wait_s())
        if seconds:  # the shell hands the battle to its fallback after slow answers
            args["timeout_s"] = max(float(args.get("timeout_s") or 0.0), seconds + SEARCH_SLOW_S)
            args["hard_timeout_s"] = max(float(args.get("hard_timeout_s") or 0.0), seconds + SEARCH_HARD_S)
    command = [sys.executable if part == PYTHON else part for part in cfg.command] if cfg.command else None
    return cfg.model_copy(update={"command": command, "player_args": args or cfg.player_args})


def policy_settings(cfg: CGConfig) -> dict:
    """cg.rules, cg.search, cg.choice, cg.value_calibration, cg.preview_search as the policy's keyword arguments."""
    return {"rules": cfg.rules.args(), "search": cfg.search.args(), "choice": cfg.choice.args(),
            "value_calibration": cfg.value_calibration.args(), "preview_search": cfg.preview_search.args()}


def policy_kwargs(cfg: CGConfig) -> dict:
    """The neural player's Policy keyword arguments as the live player gets them, for tools that build one."""
    args = resolved(cfg).player_args or {}
    return {"device": args["device"], **args.get("policy_args", {})}


def with_log_dir(cfg: CGConfig, folder: Path) -> CGConfig:
    """The config with CG's log_dir, and a model player's, set to `folder`."""
    player_args = cfg.player_args
    if expects_model(cfg) or "log_dir" in (player_args or {}):
        player_args = {**(player_args or {}), "log_dir": str(folder)}
    if cfg.transport == "inprocess":
        return cfg.model_copy(update={"args": {**cfg.args, "log_dir": str(folder)}, "player_args": player_args})
    command = list(cfg.command or [])
    at = command.index("--log-dir") if "--log-dir" in command[:-1] else None
    if at is None:
        command += ["--log-dir", str(folder)]
    else:
        command[at + 1] = str(folder)
    return cfg.model_copy(update={"command": command, "player_args": player_args})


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
    found = status.get("player_status")
    if with_scorer(cfg):
        return scorer_problems(found, cfg)
    if found is None:
        return ["no player_status: the model player is not in place"] if expects_model(cfg) else []
    if not isinstance(found, dict):
        return [f"player_status is not an object: {found}"]
    out = []
    if found.get("layout_ok") is not True:
        out.append(f"layout_ok is {found.get('layout_ok')}")
    if found.get("mismatch") != []:
        out.append(f"mismatch {found.get('mismatch')}")
    if found.get("allow_mismatch") is not False:
        out.append(f"allow_mismatch is {found.get('allow_mismatch')}")
    if found.get("handed_to_fallback") is not False:
        out.append(f"handed_to_fallback is {found.get('handed_to_fallback')}")
    wanted = checkpoint(cfg)
    if wanted is not None and not _same_file(found.get("checkpoint"), wanted):
        out.append(f"checkpoint {found.get('checkpoint')} is not the configured {wanted}")
    return out


def scorer_problems(found: Any, cfg: CGConfig) -> list[str]:
    """Lookahead's player_status with a scorer (SCORER.md 0.3 section 9): present, `scorer_errors` and `fallback`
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

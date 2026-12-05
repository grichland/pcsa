"""Settings for the tests, taken from the shipped config/agent.yaml so that no value is repeated here."""

from __future__ import annotations

from functools import cache
from typing import Any

from pcsa.common import paths
from pcsa.common.config import AgentConfig, CGConfig, Config, load_config

SHIPPED = paths.repo_root() / "config" / "agent.yaml"


def shipped(*overrides: str) -> Config:
    """config/agent.yaml with `overrides` (section.key=value) and no environment overrides."""
    return load_config(SHIPPED, overrides, environ={})


@cache
def _agent() -> AgentConfig:
    return shipped().agent


def on_cpu(cfg: CGConfig) -> CGConfig:
    """`cfg` with its scorer on the CPU: the shipped config puts the network on the GPU, and tests hide it."""
    args = dict(cfg.player_args or {})
    if isinstance(args.get("scorer_args"), dict):
        args["scorer_args"] = {**args["scorer_args"], "device": "cpu"}
    return cfg.model_copy(update={"player_args": args})


def section(name: str, **changes: Any) -> Any:
    """One section of the shipped agent config (e.g. "degrade"), with `changes` checked by its class."""
    value = getattr(_agent(), name)
    return type(value).model_validate({**value.model_dump(), **changes})


def cg_config(**changes: Any) -> CGConfig:
    """The shipped cg section without a command, player, environment or log folder, with `changes`."""
    base = _agent().cg.model_dump()
    base.update(command=None, player=None, player_args=None, env={}, run_log_dir=None)
    return CGConfig.model_validate({**base, **changes})

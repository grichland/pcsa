# Development

```
uv sync --group dev --extra torch
uv run poe check        # ruff, pyright, import-linter, pytest
```

CI runs the same checks on Windows (with Champions Gym and torch) and on Ubuntu (without Champions Gym, whose
wheel is Windows x64 only; the tests that need it skip there).

## Tests

`pytest` leaves out two markers by default: `torch` (the sprite trainer's end-to-end run) and `ocr` (the real
OCR engine instead of cached boxes). Select them with `uv run pytest -m torch` or `-m ocr`. Tests that need local
data not in the repository (screenshots, recorded runs, a pcsa-modeling checkout) skip when it is missing.

Tests build their settings from `config/agent.yaml` through `tests/configs.py`, so no value is repeated in a test.

## Rules the checks enforce

- Every setting's value is written in `config/agent.yaml` only; the settings classes in `common/config.py` carry
  types and checks, no defaults (`tests/unit/test_config_source.py`). Measured pixel
  thresholds stay named constants next to the vision code that uses them.
- `time.*` only in `common/clock.py`, `Path(...).parents` only in `common/paths.py`, `print` only in `cli.py` and
  `common/setup.py`. Files stay under 400 lines and functions under 60 (`tests/unit/test_code_limits.py`); the
  scorer's `model.py`, `decide.py` and `contract.py` are exempt.
- The import rules in `.importlinter` (listed in `ARCHITECTURE.md`).
- `docs/configuration.md` is generated from `config/agent.yaml` and must be current.
- Lines are at most 118 characters (ruff). The repository is linted with `ruff check`, not reformatted.

## Tools

Each tool states its usage in its docstring and reads its settings from `config/agent.yaml` (`--set` to change
one).

| Tool | What it does |
|---|---|
| `tools/config_reference.py` | Writes `docs/configuration.md` from `config/agent.yaml`. |
| `tools/lookahead_files.py` | Writes `assets/sets/lookahead_brings.json`, the bring rates of Champions Gym's `lookahead` player, from `opponent_preview_rates.json`; rerun it after `preview_rates.py` (`--check` compares without writing, and a test fails on a stale file). It also writes `assets/sets/lookahead_builds.json` from the builds store, for training and the replay tools; play gets its builds from Champions Gym's pool. |
| `tools/preview_rates.py` | Counts each opposing species' bring rate at team preview from recorded battles into `assets/sets/opponent_preview_rates.json`. |
| `tools/seen_builds.py` | Learns the opposing builds recorded battles revealed into `assets/sets/seen_builds.json`. |
| `tools/catalog/battle_log.py` | Measures every recorded battle-log row and writes `docs/reference/battle-log.md`. |
| `tools/data/cg_tables.py`, `check_stopgap.py`, `stopgap_append.py` | Write, check and extend `assets/game/cg/` from a Champions Gym checkout. |
| `tools/builds_*.py` | The builds sweep: evidence cards, the canonical store of opposing builds (`assets/sets/builds_md.json.gz`), the team layer and the exports. Run as the steps of the builds-sweep skill (`.claude/skills/builds-sweep/SKILL.md`). |
| `tools/replay_decision.py`, `replay_variants.py` | Replay one recorded decision through a fresh Champions Gym Server and ask it again, of a chosen player or of variants of the live player. |
| `tools/data/showdown_wordings.py` | Lists Showdown battle messages of the Reg M-D pool that pcsa cannot read or convert yet. |
| `scripts/curate_frames.py` | Builds the perception test corpus from saved run frames. |

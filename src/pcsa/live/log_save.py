"""The battle's log files, written while the battle is on and again when it ends.

Saved after every visit to the log that changed it, so a crashed battle keeps what was read; `finalize` writes the
final versions.
"""

from __future__ import annotations

from pcsa.battle.teams import Team
from pcsa.common import log
from pcsa.phone.rank import rank_text
from pcsa.run.battle_state import BattleRecord
from pcsa.run.recorder import Recorder


def standard_header(b: BattleRecord, team: Team | None, seed: int) -> dict:
    picked = ", ".join(
        f"{name} (roster row {row + 1})" for name, row in zip(b.names, b.requested or [], strict=False)
    )
    asked = {}
    if b.requested_at_preview is not None:  # the team brought differs from the one asked for
        asked = {"team_asked_at_preview": ", ".join(str(b.roster[i]) for i in b.requested_at_preview)}
    return {
        "battle_id": b.battle_id,
        "battle_number": b.index,
        "started": b.started_at,
        "own_team": team.name if team else "unknown",
        "own_rank_before": rank_text(b.rank_before),
        "own_rank_after": rank_text(b.rank_after),
        "team_requested": picked or "unknown",
        **asked,
        "lead_observed": b.observed.get("lead") or "unknown",
        "opponents_seen": ", ".join(b.opponents) or "none",
        "opponent_preview": ", ".join(getattr(m, "name", None) or "?" for m in b.opponent_preview) or "unknown",
        "outcome": b.outcome or "unknown",
        "outcome_source": b.outcome_source or "none",
        "seed": seed,
    }


def write_log(recorder: Recorder, b: BattleRecord, team: Team | None, seed: int) -> None:
    """Every log file of the battle, from what has been collected so far."""
    b.log.save(recorder.dir / b.dir)
    recorder.write_text(f"{b.dir}/battle_log.txt", b.log.standard_text(standard_header(b, team, seed), b.actions))


class LogSaver:
    """Writes the log files after a visit to the log, only when the log is not what was last written."""

    def __init__(self, recorder: Recorder, seed: int) -> None:
        self.rec = recorder
        self.seed = seed
        self._written: int | None = None

    def after_visit(self, b: BattleRecord, team: Team | None) -> bool:
        """True when the files were written. Never raises: a log that cannot be saved does not stop the turn."""
        try:
            notes = tuple(len(rows) for _, rows in sorted(b.log.row_notes.items()))
            mark = hash((b.battle_id, b.log.text(), len(b.log.coverage), len(b.log.failures), notes))
            if mark == self._written:
                return False
            write_log(self.rec, b, team, self.seed)
            self._written = mark
            return True
        except Exception as error:
            log.warning("log_save_failed", battle=b.index, reason=f"{type(error).__name__}: {error}")
            return False


def rewrite_rank_after(
    recorder: Recorder, b: BattleRecord, team: Team | None, seed: int, count_forfeits: bool
) -> None:
    """A finished battle's battle_log.txt and battle.json again, for a rank read after them: `finalize` writes them on
    the result screen, before the rewards and options screens show the rank (runs 20261204-151740-run and
    20261204-153645-run logged own_rank_after: unknown in every battle). Never raises."""
    try:
        write_log(recorder, b, team, seed)
        counts = count_forfeits or b.outcome not in ("opponent_forfeit",)
        recorder.write_json(f"{b.dir}/battle.json", b.summary(seed, counts))
    except Exception as error:
        log.warning("rank_after_save_failed", battle=b.index, reason=f"{type(error).__name__}: {error}")

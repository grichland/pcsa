"""CG's anomalies per battle. A reply's `notes.anomalies` counts all that CG's session holds: the Builder's for this
battle ("builder") and the rest ("session", "python"...), which stay from earlier battles until CG restarts. So a
battle starts from what earlier battles left (`Held`), and only a rise over the last reply's count is new. Replies
carry the count only; the texts come from CG's status after battle_end."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

BUILDER = "builder"  # the one source CG keeps per battle
SHORT = 80  # characters of one anomaly's text in a warning
NAMED = 10  # anomalies named in one warning


def _key(entry: dict) -> tuple:
    return entry.get("source"), entry.get("at"), entry.get("what")


def listed(status: dict) -> list[dict] | None:
    """CG status's anomaly list; None when the status has none (an error)."""
    found = status.get("anomalies")
    return [e for e in found if isinstance(e, dict)] if isinstance(found, list) else None


def short(entries: list[dict]) -> list[str]:
    """Each anomaly as "source: what", cut to SHORT characters; at most NAMED of them."""
    out = []
    for entry in entries[:NAMED]:
        text = f"{entry.get('source')}: {entry.get('what')}"
        out.append(text if len(text) <= SHORT else text[: SHORT - 3] + "...")
    return out


@dataclass
class Held:
    """What CG's session holds from earlier battles: their anomalies but the Builder's, and the count a new
    battle's first reply starts from."""

    entries: list[dict] = field(default_factory=list)
    count: int = 0

    def of_battle(self, status: dict) -> list[dict] | None:
        """This battle's anomalies in CG's status after battle_end: the Builder's and those not held before it."""
        found = listed(status)
        if found is None:
            return None
        before, out = Counter(_key(e) for e in self.entries), []
        for entry in found:
            if entry.get("source") != BUILDER and before[_key(entry)] > 0:
                before[_key(entry)] -= 1
                continue
            out.append(entry)
        return out

    def after(self, status: dict, last_count: int) -> Held:
        """What the next battle starts from: the status's anomalies but the Builder's; without a list, the battle's
        last count (no false warning, though one new anomaly may then go unnamed)."""
        found = listed(status)
        if found is None:
            return Held(self.entries, max(last_count, self.count))
        kept = [e for e in found if e.get("source") != BUILDER]
        return Held(kept, len(kept))

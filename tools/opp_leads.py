"""How readily each opposing species leads: assets/sets/opp_leads.json, read by pcsa.cg.pick (cg.lead_odds).

    python tools/opp_leads.py

One strength per species, fitted to the leads of every recorded battle: the odds over a team of six are the softmax
of its members' strengths, and RIDGE pulls rarely met species to 0 (an even guess)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from pcsa.battle.ids import to_id

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "sets" / "opp_leads.json"
RIDGE = 2.0


def leads() -> list[tuple[list[str], int]]:
    """(their six, which of them led), one per recorded battle that shows both."""
    out = []
    for path in sorted(ROOT.glob("output/runs/*/battle-*/events.json")):
        events = json.loads(path.read_text(encoding="utf-8"))["events"]
        six = next(([to_id(s) for s in e["opp_preview"]] for e in events if e.get("opp_preview")), [])
        lead = next((to_id(e["mon"]) for e in events if e.get("k") == "enter" and e.get("side") == "opp"
                     and e.get("mon")), None)  # fmt: skip
        if lead in six and len(set(six)) == 6:
            out.append((six, six.index(lead)))
    return out


def fit(rows: list[tuple[list[str], int]], ridge: float = RIDGE) -> dict[str, float]:
    species = sorted({s for six, _ in rows for s in six})
    number = {s: i for i, s in enumerate(species)}
    teams = np.array([[number[s] for s in six] for six, _ in rows])
    led = teams[np.arange(len(rows)), [i for _, i in rows]]
    strength = np.zeros(len(species))
    for _ in range(400):
        odds = np.exp(strength[teams])
        odds /= odds.sum(1, keepdims=True)
        slope, curve = np.zeros(len(species)), np.zeros(len(species))
        np.add.at(slope, teams, -odds)
        np.add.at(slope, led, 1)
        np.add.at(curve, teams, odds * (1 - odds))
        strength += 0.5 * (slope - ridge * strength) / (curve + ridge)
    return dict(zip(species, strength.round(4).tolist(), strict=True))


def main() -> int:
    rows = leads()
    strength = fit(rows)
    led = Counter(six[i] for six, i in rows)
    table = {"battles": len(rows), "led": dict(sorted(led.items())), "strength": strength}
    OUT.write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{OUT.relative_to(ROOT)}: {len(rows)} battles, {len(strength)} species")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

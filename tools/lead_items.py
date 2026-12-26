"""What opposing Pokemon held, overall and when they led: assets/sets/lookahead_leads.json, facts for Champions Gym.

    python tools/lead_items.py

Counts come from the reviewed builds' confirmed items and from Mega Stones seen in live battles. A Pokemon that leads
holds other items than one that comes in later (a lead Charizard is mostly Y); Champions Gym does the weighting."""

from __future__ import annotations

import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "sets" / "lookahead_leads.json"


def plain(name: str) -> str:
    return "".join(c for c in name.lower() if c.isalnum())


def reviewed() -> dict[str, dict[str, str]]:
    """Battle id -> species -> the item a review confirmed."""
    out: dict[str, dict[str, str]] = defaultdict(dict)
    store = ROOT / "assets" / "sets" / "builds_md.json.gz"
    records = json.loads(gzip.decompress(store.read_bytes()))["records"]
    for record in records.values():
        item = (record.get("confirmed") or {}).get("item")
        if item:
            out[record["battle_id"]][plain(record["species"])] = plain(item)
    return out


def counts() -> dict[str, dict[str, dict[str, int]]]:
    known = reviewed()
    table: dict[str, dict[str, Counter]] = defaultdict(lambda: {"all": Counter(), "lead": Counter()})
    for path in sorted(ROOT.glob("output/runs/*/battle-*/cg-messages.jsonl")):
        battle, entered, held = "", [], {}
        for line in path.read_text(encoding="utf-8").splitlines():
            message = json.loads(line)["message"]
            battle = message.get("battle") or battle
            for event in message.get("events") or [] if message.get("type") == "events" else []:
                if event.get("side") != "opp":
                    continue
                if event["k"] == "enter" and event["mon"] not in entered:
                    entered.append(event["mon"])
                elif event["k"] == "mega_stone":
                    held[event["mon"]] = event["stone"]
        for mon in entered:
            item = held.get(mon) or known.get(battle, {}).get(mon)
            if item:
                table[mon]["all"][item] += 1
                if mon == entered[0]:
                    table[mon]["lead"][item] += 1
    return {m: {k: dict(sorted(c.items())) for k, c in t.items()} for m, t in sorted(table.items()) if t["lead"]}


def main() -> int:
    table = counts()
    OUT.write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{OUT.relative_to(ROOT)}: {len(table)} species, {sum(sum(t['lead'].values()) for t in table.values())} leads")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

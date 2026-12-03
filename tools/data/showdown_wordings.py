"""Report Showdown's battle messages for the Reg M-D pool that pcsa cannot read or convert yet: the work list for
mapping each text by hand (assets/game/log_wordings.json for the wording, battle/showdown_events.py for its event).

usage: python tools/data/showdown_wordings.py

Lists every battle_text.json template of a legal move, ability or item (and the generic "default" messages) that is
a real battle message (not Showdown's interface strings, Dynamax, Z-Move or Tera text, bracketed hints or two-line
texts), as the wording pcsa would record ({TEAM} written {SIDE}: the game says "the opposing side", moto g play
2 Dec 2026), with whether the wording check passes and what the converter makes of it today. Nothing is written:
each text is decided by hand, so the list of what Champions Gym must handle is explicit.
"""

from __future__ import annotations

import json
import re

from pcsa.battle import game
from pcsa.battle.log_rows import RawRow
from pcsa.events.live import Converter
from pcsa.events.live_ids import Teams
from pcsa.phone.log_wording import check

SKIP_KEYS = {"desc", "shortDesc", "weatherName"}
SKIP_EFFECTS = {"ui", "dynamax", "healreplacement", "crit"}
SKIP_KEY_PARTS = ("ZEffect", "Gmax", "Tera", "Ultra", "Dynamax", "action", "notify", "might", "locked", "choose")
HOLE = {"POKEMON": "MON", "TARGET": "MON", "SOURCE": "MON", "ITEM": "ITEM", "MOVE": "MOVE", "ABILITY": "ABILITY",
        "TEAM": "SIDE", "NUMBER": "N", "STAT": "STATS", "TYPE": "TYPE"}  # fmt: skip
SAMPLE = {"MON": "Garchomp", "ITEM": "Leftovers", "MOVE": "Protect", "ABILITY": "Intimidate",
          "SIDE": "the opposing side", "N": "2", "STATS": "Attack", "TYPE": "Fire"}  # fmt: skip


def entries() -> list[dict]:
    raw = json.loads(game.asset_path("battle_text.json").read_text(encoding="utf-8"))
    return raw.get("entries") or next(v for v in raw.values() if isinstance(v, list))


def holes(template: str) -> list[str]:
    return [re.sub(r"\d+$", "", h) for h in re.findall(r"\{([A-Z0-9]+)\}", template)]


def real_message(row: dict, pool: dict[str, set[str]]) -> bool:
    template, key = row["template"], row["key"]
    if key in SKIP_KEYS or row["effect"] in SKIP_EFFECTS or any(p in key for p in SKIP_KEY_PARTS):
        return False
    if row["section"] in pool and row["effect"] not in pool[row["section"]]:
        return False
    if template.startswith(("(", "[")) or "\n" in template or "INFLECT" in template or len(template) < 8:
        return False
    return all(h in HOLE for h in holes(template))


def wording(template: str) -> str:
    return re.sub(r"\{([A-Z0-9]+)\}", lambda m: "{" + HOLE[re.sub(r"\d+$", "", m[1])] + "}", template)


def sample(text: str) -> str:
    out = re.sub(r"\{([A-Z]+)\}", lambda m: SAMPLE[m[1]], text)
    return out[0].upper() + out[1:]


def main() -> None:
    pool = {s: set(game.cg_table(s)) for s in ("moves", "abilities", "items")}
    convert = Converter(Teams(("Garchomp", "Steelix"), ("Kingambit", "Roserade")))
    seen: set[str] = set()
    for row in entries():
        if not real_message(row, pool):
            continue
        text = wording(row["template"])
        message = sample(text)
        read = check("", message).valid
        event = convert.row(RawRow("T1#0", 1, 0, message, "", message))
        if (read and event["k"] != "unread") or (text, row["effect"], row["key"]) in seen:
            continue
        seen.add((text, row["effect"], row["key"]))
        status = ("wording ok" if read else "no wording") + ", " + ("unread" if event["k"] == "unread" else event["k"])
        print(f"{row['section']}\t{row['effect']}\t{row['key']}\t{row['name']}\t{status}\t{text}")


if __name__ == "__main__":
    main()

"""Writes tests/fixtures/watch_search_run: battle 1 of tests/fixtures/watch_run answered again by CG's lookahead.

The recorded CG messages of that battle (tests/cg/data/neural-148-battle-1.jsonl) go through pcsa.cg.serve with the
player "lookahead@depth=2,rules=1"; each order reply, with its `notes.search` and `view` as CG and serve wrote them,
becomes a decision record (notes.cg). The battle's events are the recorded ones, so the game went on as it did for
the network, not as lookahead chose: CG corrects its picks from them (`corrections`). From watch_run: the battle's
log, its team preview request, our team sheet, and events.jsonl up to the end of battle 1 with the choices replaced
by lookahead's. Decision 0 has 10 worlds (only their lead out), decision 3 a rule-closed action, and decision 4
world ids replaced since decision 3.
Run: .venv/Scripts/python.exe tests/run/make_search_fixture.py (needs champions_gym)
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from pcsa.cg.serve import Server

REPO = Path(__file__).resolve().parents[2]
MESSAGES = REPO / "tests" / "cg" / "data" / "neural-148-battle-1.jsonl"
SOURCE = REPO / "tests" / "fixtures" / "watch_run"
TARGET = REPO / "tests" / "fixtures" / "watch_search_run"
PLAYER = "lookahead@depth=2,rules=1"
KIND = {"turn": "action", "replace": "forced"}


def dump(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


def replies() -> tuple[dict, list[dict]]:
    """(the preview reply, the order replies) of lookahead over the recorded messages."""
    server = Server(PLAYER)
    preview, orders = {}, []
    for line in MESSAGES.read_text(encoding="utf-8").splitlines():
        sent = json.loads(line)
        if sent["dir"] != "sent":
            continue
        reply = server.handle(sent["message"])
        if isinstance(reply, dict) and "picks" in reply:
            preview = reply
        elif isinstance(reply, dict) and "order" in reply:
            orders.append(reply)
    return preview, orders


def order_text(order: dict, view: dict, names: list[str]) -> tuple[str, str]:
    """('/choose move x [mega]' or '/choose switch Name', pcsa's choice label) for CG's order."""
    if order["kind"] == "switch":
        species = [m["species"] for m in view["own"]]
        slot = [species[i] for i in view["picks"]].index(order["mon"])
        return f"/choose switch {names[species.index(order['mon'])]}", f"switch{slot}"
    active = next(m for m in view["own"] if m.get("active") and not m.get("fainted"))
    slot = [m[0] for m in active["moves"]].index(order["move"])
    mega = order.get("mega")
    return f"/choose move {order['move']}{' mega' if mega else ''}", f"{'mega+' if mega else ''}move{slot}"


def legal_orders(cg: dict, names: list[str]) -> list[str]:
    view, out = cg["view"], []
    own = view["own"]
    active = next(m for m in own if m.get("active") and not m.get("fainted"))
    for action in cg["legal"]:
        if action >= 8:  # noqa: PLR2004
            out.append(f"/choose switch {names[view['picks'][action - 8]]}")
        else:
            out.append(f"/choose move {active['moves'][action % 4][0]}{' mega' if action >= 4 else ''}")  # noqa: PLR2004
    return out


def main() -> None:
    preview, orders = replies()
    template = json.loads((SOURCE / "battle-1" / "decisions" / "0000-action.json").read_text(encoding="utf-8"))
    names = template["own_names"]
    if TARGET.exists():
        shutil.rmtree(TARGET)
    out = TARGET / "battle-1"
    out.mkdir(parents=True)
    shutil.copy(SOURCE / "battle-1" / "battle_log.txt", out / "battle_log.txt")
    shown = json.loads((SOURCE / "battle-1" / "team_preview.json").read_text(encoding="utf-8"))
    shown["cg"] = preview.get("notes") or {}
    shown["decision"] = {**shown["decision"], "picks": preview.get("picks")}
    dump(out / "team_preview.json", shown)
    labels = []
    for reply in orders:
        cg = reply["notes"]
        order, choice = order_text(reply["order"], cg["view"], names)
        labels.append(choice)
        kind = KIND[cg["kind"]]
        dump(out / "decisions" / f"{reply['seq']:04d}-{kind}.json", {
            "schema": "pcsa-decision/4", "battle_id": template["battle_id"], "sequence": reply["seq"],
            "request_id": reply["seq"], "kind": kind, "choice": choice, "order": order, "degrade": "player",
            "reason": "player answer", "legal": legal_orders(cg, names), "dropped": [], "notes": {"cg": cg},
            "player": "cg", "own_export": template["own_export"], "own_names": names, "turn": cg["turn"],
        })  # fmt: skip
    dump(TARGET / "manifest.json", {"schema": "pcsa-run-manifest/1", "producer": "tests/run/make_search_fixture.py",
                                    "decision_schema": "pcsa-decision/4", "player": "cg",
                                    "player_params": {"player": PLAYER}})  # fmt: skip
    events, decided = [], iter(labels)
    picks = [names[i] for i in preview.get("picks") or []]
    for line in (SOURCE / "events.jsonl").read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event.get("battle") not in (None, 1) or event.get("event") == "observation":
            continue
        if event.get("event") == "decision" and event.get("kind") == "team":
            event = {**event, "team": preview.get("picks"), "names": picks}
        elif event.get("event") == "decision":
            choice = next(decided)
            event = {**event, "choice": choice}
        elif event.get("event") == "turn" and event.get("battle") == 1:
            forced = event.get("action", "").startswith("forced")
            event = {**event, "action": f"forced-{choice}" if forced else choice}
        events.append(json.dumps(event, ensure_ascii=False))
        if event.get("event") == "battle_end":
            break
    (TARGET / "events.jsonl").write_text("\n".join(events) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

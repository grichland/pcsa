"""Evidence cards of the builds sweep: one per opposing Pokémon of every battle's preview, from what the battle
showed, into output/builds_sweep/cards-YYYY-MM-DD.json (one file per run date, the run folder's date).

    uv run python tools/builds_cards.py extract [--since 20261204] [--runs RUN ...] [--replay] [--unfinished]

A battle is output/runs/<run>/battle-N/ with cg-messages.jsonl (the messages pcsa sent Champions Gym and its
replies). A card ("<battle_id>/<species_id>") holds:
- revealed: the moves it used (not called ones), its item and how it showed (shown, consumed, removed, mega
  stone), its ability (not a Mega's own) and Mega form, as tools/seen_builds.py reads them;
- speed: every turn both sides moved, with our effective speed (our build from battle_start), who moved first and
  the caveats (priority, Trick Room, order items and abilities, their stage, paralysis, Tailwind), and the speed
  stat and Speed points per nature class the usable facts allow (tools/builds_speed.py);
- damage: the HP% each of our attacks took, with our attacking stat, stage and their screens;
- world_builds: the builds lookahead's worlds carried for it at the last decision that searched, by share of
  their weight: the replies' notes as recorded, else the battle replayed through network/make_seen_teams.py
  (--replay always replays); cached per battle under output/builds_cards_cache/;
- pool_matches: the top five of CG's shipped pool, tools/seen_builds.py's Reg M-D sightings (ladder) and the
  store's builds (assets/sets/builds_md.json) by agreement with the revealed parts, then count.
A battle with no battle_end whose messages changed in the last hour is still being played: left out unless
--unfinished. Output is sorted and stable.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from builds_common import (
    CARDS_SCHEMA,
    ROOT,
    STATS,
    SWEEP,
    Lex,
    agreement,
    agrees,
    battle_date,
    json_text,
    ladder_builds,
    load_store,
    plain,
    pool_builds,
    to_id,
    write_text,
)
from builds_speed import CardTracker, speed_bounds
from seen_builds import NOT_MOVES, species_key

from pcsa.network.builds import Dex

RUNS = ROOT / "output" / "runs"
CACHE = ROOT / "output" / "builds_cards_cache"
NETWORK = ROOT / "network"
BRINGS = ROOT / "assets" / "sets" / "lookahead_brings.json"
TOP = 5
WORLD_TOP = 8
LIVE_SECONDS = 3600
CONSUMED = ("berry", "focussash", "whiteherb", "mentalherb", "powerherb", "gem", "seed")


def battles(runs: Path, since: str, only: list[str]) -> list[tuple[str, Path]]:
    """(run, battle folder) of every battle with messages, oldest run first."""
    out = []
    for run in sorted(p for p in runs.glob("*-run") if p.is_dir()):
        if (only and run.name not in only) or (not only and run.name[: len(since)] < since):
            continue
        folders = sorted(run.glob("battle-*"), key=lambda p: int(p.name.split("-")[1]) if p.name[7:].isdigit() else 0)
        out += [(run.name, b) for b in folders if (b / "cg-messages.jsonl").is_file()]
    return out


def read_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and isinstance(row.get("message"), dict):
            rows.append(row)
    return rows


def in_play(folder: Path, sent: list[dict], now: float) -> bool:
    ended = any(m.get("type") == "battle_end" for m in sent)
    return not ended and now - (folder / "cg-messages.jsonl").stat().st_mtime < LIVE_SECONDS


class Reveals:
    """What one battle's events showed of each of their Pokémon, keyed by preview species id."""

    def __init__(self, preview: list[str], lex: Lex) -> None:
        self.preview, self.lex = preview, lex
        self.moves: dict[str, list[str]] = collections.defaultdict(list)
        self.item: dict[str, tuple[str, str]] = {}
        self.ability: dict[str, str] = {}
        self.mega: dict[str, str] = {}
        self.brought: set[str] = set()
        self.transformed: set[str] = set()

    def key(self, mon: str) -> str:
        return species_key(mon, self.preview, self.lex)

    def feed(self, events: list[dict]) -> None:
        for e in events:
            if isinstance(e, dict) and e.get("side") == "opp" and e.get("mon"):
                self._one(e, self.key(to_id(e["mon"])))

    def _one(self, e: dict, sp: str) -> None:
        k = e.get("k")
        if k == "enter":
            self.brought.add(sp)
        elif k == "transform":
            self.transformed.add(sp)
        elif k == "move" and not e.get("called_by") and sp not in self.transformed:
            mv = to_id(e.get("move"))
            if mv and mv not in NOT_MOVES and mv not in self.moves[sp]:
                self.moves[sp].append(mv)
        elif k == "ability" and e.get("ability"):
            self.ability.setdefault(sp, to_id(e["ability"]))
        elif k == "mega" and e.get("form"):
            self.mega[sp] = to_id(e["form"])
        elif k == "mega_stone" and e.get("stone"):
            self.item.setdefault(sp, (to_id(e["stone"]), "mega stone"))
        elif k == "item" and e.get("item") and e.get("what") not in ("received", "found"):
            self.item.setdefault(sp, (to_id(e["item"]), item_how(to_id(e["item"]), e.get("what"))))

    def revealed(self, sp: str) -> dict:
        lex = self.lex
        form = self.mega.get(sp)
        item, how = self.item.get(sp, (None, None))
        if form and item is None:
            item, how = to_id((lex.species.get(form) or {}).get("requiredItem")) or None, "mega stone"
        ab = self.ability.get(sp)
        if ab and ab not in lex.legal(sp):
            ab = None  # a Mega's own ability, or one it did not hold from the start
        return {"moves": [lex.moves.get(m, m) for m in self.moves.get(sp, [])],
                "item": lex.items.get(item, item) if item else None, "item_how": how,
                "ability": lex.abilities.get(ab, ab) if ab else None,
                "mega": lex.name(form) if form else None}  # fmt: skip


def item_how(item: str, what: object) -> str:
    if what == "removed":
        return "removed"
    if what == "used" or any(item.endswith(c) or item == c for c in CONSUMED):
        return "consumed"
    return "shown"


def world_summary(search: dict | None) -> list[dict]:
    """The recorded or replayed search's worlds, cut to what a card needs."""
    out = []
    for w in (search or {}).get("worlds") or []:
        three = [{k: m.get(k) for k in ("mon", "item", "ability", "nature", "points", "moves", "build")}
                 for m in w.get("three") or []]  # fmt: skip
        out.append({"weight": float(w.get("weight") or 0.0), "three": three})
    return out


def recorded_search(rows: list[dict]) -> dict | None:
    last = None
    for r in rows:
        if r.get("dir") == "received":
            search = (r["message"].get("notes") or {}).get("search") or {}
            if search.get("worlds"):
                last = search
    return last


def worlds_of(folder: Path, bid: str, rows: list[dict], replay: bool) -> tuple[str, list[dict]]:
    """(where the worlds came from, the worlds), cached per battle while its messages are unchanged."""
    f = folder / "cg-messages.jsonl"
    stamp = [f.stat().st_size, f.stat().st_mtime_ns, replay]
    cache = CACHE / f"{bid}.json"
    if cache.is_file():
        hit = json.loads(cache.read_text(encoding="utf-8"))
        if hit.get("stamp") == stamp:
            return hit["source"], hit["worlds"]
    search = None if replay else recorded_search(rows)
    source = "recorded"
    if search is None:
        if str(NETWORK) not in sys.path:
            sys.path.insert(0, str(NETWORK))
        import make_seen_teams  # noqa: PLC0415  (slow: loads the player only when a battle needs it)

        print(f"  replaying {bid} through lookahead (depth 1)")
        search, source = make_seen_teams.replay(folder, BRINGS.as_posix())[1], "replay"
    worlds = world_summary(search)
    write_text(cache, json_text({"stamp": stamp, "source": source, "worlds": worlds}, indent=None))
    return source, worlds


def world_builds(worlds: list[dict], preview: list[str], lex: Lex) -> dict[str, dict]:
    """Per preview species id: the share of world weight holding it and its builds by share of that weight."""
    held: dict[str, float] = collections.Counter()
    weight: dict[str, dict[str, float]] = collections.defaultdict(collections.Counter)
    total = sum(w["weight"] for w in worlds) or 1.0
    for w in worlds:
        for m in w["three"]:
            sp = species_key(to_id(m.get("mon")), preview, lex)
            held[sp] += w["weight"]
            b = world_build(m, sp, lex)
            if b is not None:
                weight[sp][json.dumps(b, sort_keys=True)] += w["weight"]
    out = {}
    for sp in held:
        top = sorted(weight[sp].items(), key=lambda kv: (-kv[1], kv[0]))[:WORLD_TOP]
        out[sp] = {"in_worlds": round(held[sp] / total, 4),
                   "builds": [{"share": round(n / held[sp], 4), **json.loads(k)} for k, n in top]}  # fmt: skip
    return out


def world_build(m: dict, sp: str, lex: Lex) -> dict | None:
    moves, points = m.get("moves") or [], m.get("points") or []
    if len(moves) != 4 or not m.get("item") or not m.get("ability") or not m.get("nature") or len(points) != 6:
        return None
    return {"species": lex.species_name(sp), "item": lex.items.get(m["item"], m["item"]),
            "ability": lex.abilities.get(m["ability"], m["ability"]),
            "nature": lex.natures.get(m["nature"], m["nature"]), "points": dict(zip(STATS, points, strict=True)),
            "moves": [lex.moves.get(x, x) for x in moves], "level": 50, "kind": m.get("build")}  # fmt: skip


class Matcher:
    """CG's pool, the ladder sightings and the store's builds per species id, ranked against a reveal."""

    def __init__(self, lex: Lex, store: dict) -> None:
        self.lex = lex
        self.by: dict[str, list[tuple[dict, float, str]]] = collections.defaultdict(list)
        for sid, pairs in pool_builds().items():
            self.by[sid] += [(b, n, "pool") for b, n in pairs]
        for sid, pairs in ladder_builds(lex).items():
            self.by[sid] += [(b, n, "ladder") for b, n in pairs]
        self.store: dict[str, list[tuple[dict, float, str]]] = collections.defaultdict(list)
        for key, rec in store.get("records", {}).items():
            if rec.get("reviewed_by"):  # an unreviewed seed only repeats the pool or the worlds
                self.store[to_id(rec["species"])] += [(plain(b), float(b.get("share") or 0.0), key)
                                                      for b in rec.get("builds") or []]  # fmt: skip

    def stored(self, sid: str, key: str) -> list[tuple[dict, float, str]]:
        """The reviewed store builds of a species but those of record `key`, each with its summed shares."""
        per: dict[str, list] = {}
        for b, share, k in self.store.get(sid, []):
            if k != key:
                per.setdefault(json.dumps(b, sort_keys=True), [b, 0.0])[1] += share
        return [(b, round(n, 4), "store") for b, n in per.values()]

    def top(self, sid: str, shown: dict, key: str) -> list[dict]:
        """The five that agree best with `shown` (a cosmetic form takes its base species' builds)."""
        base = self.lex.cosmetic_base(sid) or ""
        own = self.by.get(sid, []) + self.stored(sid, key)
        own = own or [({**b, "species": self.lex.species_name(sid)}, n, s)
                      for b, n, s in self.by.get(base, []) + self.stored(base, key)]  # fmt: skip
        cands = [(b, n, src) for b, n, src in own if len(b["moves"]) == 4]
        cands.sort(key=lambda c: (agrees(c[0], shown), agreement(c[0], shown), c[1]), reverse=True)
        return [{"source": src, "count": n, "agrees": agrees(b, shown), **plain(b)} for b, n, src in cands[:TOP]]


def cards_of(run: str, folder: Path, ctx: dict) -> tuple[str, dict[str, dict]] | None:
    """(battle id, its cards), or None when the battle has no battle_start or is still being played."""
    rows = read_rows(folder / "cg-messages.jsonl")
    sent = [r["message"] for r in rows if r.get("dir") == "sent"]
    start = next((m for m in sent if m.get("type") == "battle_start"), None)
    if start is None or (not ctx["unfinished"] and in_play(folder, sent, ctx["now"])):
        return None
    bid = str(start.get("battle") or json.loads((folder / "battle_id.json").read_text(encoding="utf-8"))["battle_id"])
    preview = [to_id(s) for s in start.get("opp_preview") or []]
    lex, dex = ctx["lex"], ctx["dex"]
    seen = Reveals(preview, lex)
    tracker = CardTracker(dex, own=start.get("own_team") or [], moves=ctx["moves"])
    for m in sent:
        if m.get("type") == "events":
            seen.feed(m["events"])
            tracker.feed(m["events"])
    tracker.finish()
    source, worlds = worlds_of(folder, bid, rows, ctx["replay"])
    held = world_builds(worlds, preview, lex)
    out = {}
    for slot, sp in enumerate(preview):
        out[f"{bid}/{sp}"] = card(bid, run, slot, sp, seen, tracker, held.get(sp), source, ctx)
    return bid, out


def card(bid: str, run: str, slot: int, sp: str, seen: Reveals, tracker: CardTracker, held: dict | None,
         source: str, ctx: dict) -> dict:  # fmt: skip
    lex, dex = ctx["lex"], ctx["dex"]
    revealed = seen.revealed(sp)
    facts = [f for f in tracker.facts if seen.key(f["their_mon"]) == sp]
    damage = [d for d in tracker.damage if seen.key(d["their_mon"]) == sp]
    bounds = speed_bounds(facts, dex, sp, revealed["item"], revealed["ability"])
    full = len(revealed["moves"]) == 4 and bool(revealed["item"]) and bool(revealed["ability"])
    return {"key": f"{bid}/{sp}", "battle_id": bid, "date": battle_date(bid), "run": run, "slot": slot,
            "species_id": sp, "species": lex.species_name(sp), "brought": sp in seen.brought, "revealed": revealed,
            "full_reveal": full, "speed": {"facts": facts, "bounds": bounds}, "damage": damage,
            "world_source": source, "world_builds": held or {"in_worlds": 0.0, "builds": []},
            "pool_matches": ctx["matcher"].top(sp, revealed, f"{bid}/{sp}")}  # fmt: skip


def summary(cards: dict[str, dict]) -> dict:
    gaps = sorted({c["species"] for c in cards.values() if not c["world_builds"]["builds"] and not c["pool_matches"]})
    return {"battles": len({c["battle_id"] for c in cards.values()}), "cards": len(cards),
            "brought": sum(c["brought"] for c in cards.values()),
            "with_full_reveal": sum(c["full_reveal"] for c in cards.values()),
            "with_world_builds": sum(bool(c["world_builds"]["builds"]) for c in cards.values()),
            "with_speed_bounds": sum(c["speed"]["bounds"]["min_speed"] is not None
                                     or c["speed"]["bounds"]["max_speed"] is not None for c in cards.values()),
            "gaps": gaps}  # fmt: skip


def extract(args: argparse.Namespace) -> int:
    lex = Lex()
    moves = json.loads((ROOT / "assets" / "game" / "cg" / "moves.json").read_text(encoding="utf-8"))["moves"]
    ctx = {"lex": lex, "dex": Dex.load(), "moves": moves, "matcher": Matcher(lex, load_store()),
           "replay": args.replay, "unfinished": args.unfinished, "now": datetime.now().timestamp()}  # fmt: skip
    by_run_date: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    left = []
    for run, folder in battles(args.runs_dir, args.since, args.runs or []):
        got = cards_of(run, folder, ctx)
        if got is None:
            left.append(f"{run}/{folder.name}")
            continue
        by_run_date[f"{run[:4]}-{run[4:6]}-{run[6:8]}"].update(got[1])
    every: dict[str, dict] = {}
    for day, cards in sorted(by_run_date.items()):
        cards = {k: cards[k] for k in sorted(cards)}
        every.update(cards)
        text = json_text({"schema": CARDS_SCHEMA, "run_date": day, "summary": summary(cards), "cards": cards})
        write_text(args.out / f"cards-{day}.json", text)
        print(f"cards-{day}.json: {json.dumps(summary(cards))}")
    total = {**summary(every), "left_out": left}
    write_text(args.out / "summary.json", json_text(total))
    print(json.dumps(total, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    ex = sub.add_parser("extract", help="write the cards of every battle")
    ex.add_argument("--runs-dir", type=Path, default=RUNS)
    ex.add_argument("--since", default="20261204", help="run folders whose names start at or after this")
    ex.add_argument("--runs", nargs="*", help="only these run folders (names)")
    ex.add_argument("--replay", action="store_true", help="replay every battle instead of reading its notes")
    ex.add_argument("--unfinished", action="store_true", help="also a battle still being played")
    ex.add_argument("--out", type=Path, default=SWEEP)
    args = ap.parse_args(argv)
    return extract(args)


if __name__ == "__main__":
    sys.exit(main())

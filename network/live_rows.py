"""Rows for tuning the network's opponent-action head on pcsa's live battles.

    python live_rows.py [--runs ..\\output\\runs] [--out data\\live\\rows.npz] [--limit N] [--workers N]

One row per clean turn decision: the scorer's input window in the world holding their real three and builds, and the
action their active then took. Rows are cached per battle in data/live/cache; `--workers N` rebuilds stale ones."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "tools"))

import replay_decision as rd  # noqa: E402
import replay_variants as rv  # noqa: E402

from pcsa.battle.ids import to_id  # noqa: E402
from pcsa.cg.serve import Server  # noqa: E402
from pcsa.network.scorer.contract import INPUTS  # noqa: E402

RUNS = ROOT / "output" / "runs"
CACHE = HERE / "data" / "live" / "cache"
STORE = ROOT / "assets" / "sets" / "builds_md.json.gz"
BUILDS = ROOT / "assets" / "sets" / "lookahead_builds.json"
WINDOW = 16  # the request and up to 15 earlier ones
PLAYER = "lookahead@depth=1,worlds=10,blend=1,rules=0,unseen=1,budget_ms=0,theirmega=1"
DRAG = {"roar", "whirlwind", "dragontail", "circlethrow"}  # our moves that send their active out
EJECT = {"ejectbutton", "ejectpack"}  # an item that takes its holder out; a Red Card takes the attacker out instead
LOCK = {"outrage", "petaldance", "thrash", "ragingfury"}  # a move that is repeated for two or three turns
VERSION = 3  # of the rows: a change here drops every cached battle
# What holds a Pokemon to a move (see bound): "locks" and "charges" are what this turn's events make of "lock" and
# "charge" for the next turn, "move" is the move it made this turn, "run" the turns in a row it has made that move.
BOUND = {"encore": 0, "lock": None, "charge": None, "locks": None, "charges": None, "move": None, "run": 0}


class Keeper:
    """A scorer that passes every batch on and keeps the arrays of the turn batches."""

    def __init__(self, scorer: Any) -> None:
        self.scorer, self.scale, self.info, self.history = scorer, scorer.scale, scorer.info, scorer.history
        self.calls: list[dict[str, Any]] = []

    def score(self, b: Any) -> Any:
        answer = self.scorer.score(b)
        if not getattr(b, "preview", False):
            self.calls.append({
                "world": np.array(b.world), "root": np.array(b.root).astype(bool),
                "history": np.array(b.history).astype(bool),
                "obs": {k: np.array(getattr(b.obs, k)) for k in INPUTS},
                "odds": np.array(answer["odds"]),
            })  # fmt: skip
        return answer


def _player() -> tuple[str, dict]:
    """The live player; with PCSA_ROWS_CHECKPOINT set, its scorer reads that checkpoint instead."""
    path = os.environ.get("PCSA_ROWS_CHECKPOINT")
    if not path:
        return rv.live_player()
    cfg = rv.load_config(rv.ROOT / "config" / "agent.yaml", environ={}).agent.cg
    args = dict(cfg.player_args or {})
    args["scorer_args"] = {**args["scorer_args"], "checkpoint": str(Path(path).resolve())}
    cfg = rv.startup.resolved(cfg.model_copy(update={"player_args": args}))
    return str(cfg.player), json.loads(json.dumps(cfg.player_args))


def load_scorer() -> Keeper:
    """The live player's scorer (config/agent.yaml), on the CPU, inside a Keeper."""
    from champions_gym.scorer import load_scorer as load

    _, args = _player()
    return Keeper(load(args["scorer"], {**args["scorer_args"], "device": "cpu"}))


# What is clean ----------------------------------------------------------------------------------------------------
# A battle is used up to its first decision that was not the player's own on a full log (a fallback, an overruled
# order, a gap or unasked turn, a turn missing from the log). A turn where their active did not act, or had no free
# choice (Encore, a locking move, the second turn of a charge move), gives no row.
def decisions(battle: Path) -> dict[int, dict]:
    """The controller's record of every request, by request id."""
    out = {}
    for path in sorted((battle / "decisions").glob("*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        out[int(d["request_id"])] = d
    return out


def turns(ex: list[dict], upto: int) -> list[list[dict]]:
    """The log's events before message `upto`, one list per turn (the last: what the turn just begun has so far)."""
    out: list[list[dict]] = [[]]
    for e in ex[:upto]:
        for event in (e["message"].get("events") or []) if e["message"].get("type") == "events" else []:
            if event.get("k") == "turn":
                out.append([])
            else:
                out[-1].append(event)
    return out


def bound(log: list[list[dict]], side: str) -> dict[str, dict]:
    """What holds each of `side`'s Pokemon this turn: {"encore": turns left, "lock": the locking move to repeat,
    "charge": the move it began}. A lock ends when stopped, on confusion or the third use; leaving the field ends all."""
    out: dict[str, dict] = {}
    for i, events in enumerate(log):
        for s in out.values() if i else []:  # the turn before is over
            s.update(encore=max(0, s["encore"] - 1), lock=s["locks"], charge=s["charges"])
            s.update(locks=None, charges=None, move=None)
        actor = None  # the Pokemon of `side` whose move the events now tell of
        for e in events:
            k, mine = e.get("k"), e.get("side") == side
            if k == "move":
                actor = _base(e.get("mon") or "") if mine and e.get("move") else None
            if not mine and not (actor and (k in ("miss", "protect", "fail") or e.get("how") == "immune")):
                continue
            s = out.setdefault(_base(e.get("mon") or "") if mine else actor, dict(BOUND))
            if not mine:  # its move was stopped
                s["locks"] = None
            elif k == "move" and e.get("move"):
                s["move"] = to_id(e["move"])
                s["run"] = s["run"] + 1 if s["move"] == s["lock"] else 1
                s["locks"] = s["move"] if s["move"] in LOCK and s["run"] < 3 else None
            elif k == "prepare":
                s["charges"] = s["move"]
            elif k == "volatile" and e.get("effect") == "encore":
                s["encore"] = 4 if s["move"] else 3
            elif k == "volatile_end" and e.get("effect") == "encore":
                s["encore"] = 0
            elif k == "fail" or (k == "volatile" and e.get("effect") == "confusion"):
                s["locks"] = None
            elif k in ("withdraw", "faint"):
                s.update(BOUND)
    return out


def as_ordered(ex: list[dict], at: int, played: dict | None = None) -> bool:
    """Whether the turn request `at` started is on the log with our Pokemon doing what Champions Gym ordered (or
    `played`, when pcsa's read of the opponent chose another order), or
    kept from it by something the log shows (it could not move, fainted, was put under Encore, was taken out)."""
    order = played or (ex[at]["reply"] or {}).get("order") or {}
    events, closed = _turn(ex, at)
    if closed == "turn" and not any(e.get("k") in ("move", "withdraw", "cant") for e in events):
        return False  # the turn's rows never came
    for i, e in enumerate(events):
        k = e.get("k")
        if e.get("side") != "own":
            continue
        kept = k in ("cant", "faint") or (k == "volatile" and e.get("effect") == "encore")
        if kept or (k == "enter" and e.get("forced")) or (k == "item" and to_id(e.get("item") or "") in EJECT):
            return True
        if k == "move":
            return order.get("kind") == "move" and to_id(order.get("move") or "") == to_id(e.get("move") or "")
        if k == "withdraw":
            entered = next((x for x in events[i + 1 :] if x.get("side") == "own" and x.get("k") == "enter"), {})
            return order.get("kind") == "switch" and _base(order.get("mon") or "") == _base(entered.get("mon") or "")
    return True


def unasked(ex: list[dict], last: int, at: int) -> bool:
    """Whether a turn between the turn requests `last` and `at` was played without a request, other than by our
    Pokemon repeating the move it was locked into or finishing the one it began (or kept from doing so)."""
    log = turns(ex, at)
    for skipped in range(len(turns(ex, last)), len(log) - 1):
        held = {m for s in bound([*log[:skipped], []], "own").values() for m in (s["lock"], s["charge"]) if m}
        own = next((e for e in log[skipped] if e.get("side") == "own" and e.get("k") in ("move", "withdraw")), None)
        if not held or (own and to_id(own.get("move") or "") not in held):
            return True
    return False


def _read(record: dict) -> dict | None:
    """The order pcsa's read of the opponent played in place of Champions Gym's (cg.read_top_p), if it did."""
    cg = (record.get("notes") or {}).get("cg") or {}
    return (cg.get("read") or {}).get("played")


def clean_turns(battle: Path, ex: list[dict]) -> list[int]:
    """Indices into `ex` of the turn requests that are rows: inside the battle's clean prefix, with the next turn
    request inside it too (so the turn they started is on the log, and so is how the next one began)."""
    records, fell = decisions(battle), rd.fallback_seqs(ex)
    asked = [at for at in rd.requests(ex) if ex[at]["message"].get("kind") == "turn"]
    ok: set[int] = set()
    for at in rd.requests(ex):
        m = ex[at]["message"]
        d = records.get(int(m.get("seq", -1)))
        gap = any(e.get("k") == "gap" for e2 in ex[:at] for e in e2["message"].get("events") or []
                  if e2["message"].get("type") == "events")  # fmt: skip
        if (d is None or d.get("degrade") != "player" or d.get("log_quality") != "full" or d.get("gaps")
                or m.get("seq") in fell or gap or m.get("replay")):  # fmt: skip
            break
        before = [x for x in asked if x < at]
        if at in asked and (not as_ordered(ex, at, _read(d)) or (before and unasked(ex, before[-1], at))):
            break
        ok.add(at)
    return [at for at, after in zip(asked, asked[1:], strict=False) if at in ok and after in ok]


# What they did ----------------------------------------------------------------------------------------------------
def _turn(ex: list[dict], at: int) -> tuple[list[dict], str | None]:
    """(the log's events of the turn request `at` started, what closes them: "turn", "end", or None so far)."""
    out: list[dict] = []
    for e in ex[at + 1 :]:
        if e["message"].get("type") != "events":
            continue
        for event in e["message"].get("events") or []:
            if event.get("k") in ("turn", "end"):
                return out, str(event["k"])
            out.append(event)
    return out, None


def turn_events(ex: list[dict], at: int) -> list[dict]:
    """The log's events of the turn request `at` started: the `events` messages after it, up to the next turn."""
    return _turn(ex, at)[0]


def their_action(events: list[dict], active: str) -> dict | None:
    """What their active chose this turn: {"kind": "move", "move", "mega"} or {"kind": "switch", "mon"}; None when
    it did not act, or left the field by our doing."""
    mega, ours_drag = False, False
    for i, e in enumerate(events):
        k, side = e.get("k"), e.get("side")
        if side == "own" and k in ("move", "item"):  # a move that drags, or our Red Card
            ours_drag = ours_drag or to_id(e.get("move") or "") in DRAG or to_id(e.get("item") or "") == "redcard"
        if side != "opp":
            continue
        mon = _base(e.get("mon") or "")
        if k == "item" and to_id(e.get("item") or "") in EJECT:
            return None
        if k == "mega" and mon == active:
            mega = True
        elif k == "move":
            return {"kind": "move", "move": to_id(e["move"]), "mega": mega} if mon == active and e.get("move") else None
        elif k == "faint" and mon == active:
            return None
        elif k == "withdraw" and mon == active:
            if ours_drag:
                return None
            entered = next((x for x in events[i + 1 :] if x.get("side") == "opp" and x.get("k") == "enter"), None)
            return {"kind": "switch", "mon": _base(entered["mon"])} if entered and entered.get("mon") else None
    return None


def forced(log: list[list[dict]], events: list[dict], active: str, action: dict) -> str | None:
    """Why `action` was no free choice of their active, when it was none. `log` is turns() up to the request,
    `events` the turn's own. The observation offers every move on such a turn, so it cannot be a row."""

    def theirs(e: dict, k: str) -> bool:
        return e.get("k") == k and e.get("side") == "opp" and _base(e.get("mon") or "") == active

    held = bound(log, "opp").get(active) or {}
    acted = next((i for i, e in enumerate(events) if theirs(e, "move")), len(events))
    if any(theirs(e, "volatile") and e.get("effect") == "encore" for e in events[:acted]):
        return "our Encore came before their move"
    if held.get("encore"):
        return "their active was under Encore"
    move = action.get("move")
    if move and move == held.get("lock"):
        return "their active was locked into its move"
    if move and move == held.get("charge") and not any(theirs(e, "prepare") for e in events):
        return "the second turn of a move"  # a move that fires at once (Solar Beam in sun) is prepared again
    return None


def _base(mon: str) -> str:
    """A Pokemon's id without a Mega suffix."""
    sid = to_id(mon)
    for tail in ("megax", "megay", "megaz", "mega"):
        if sid.endswith(tail) and len(sid) > len(tail):
            return sid[: -len(tail)]
    return sid


def action_number(world: dict, action: dict) -> int | None:
    """The observation's number of `action` in this world, from the world's own list of their choices."""
    for order, number in zip(world.get("theirs") or [], world.get("opp_actions") or [], strict=False):
        if order.get("kind") != action["kind"]:
            continue
        if action["kind"] == "move" and to_id(order.get("move") or "") == action["move"]:
            if bool(order.get("mega")) == action["mega"]:
                return int(number)
        elif action["kind"] == "switch" and _base(order.get("mon") or "") == action["mon"]:
            return int(number)
    return None


# The replay -------------------------------------------------------------------------------------------------------
def brought(store: dict, battle_id: str) -> tuple[set[str], bool]:
    """(the ids of the opposing Pokemon the battle saw, whether any wore an Illusion)."""
    recs = {k.split("/", 1)[1]: r for k, r in store["records"].items() if k.startswith(battle_id + "/")}
    illusion = any((r.get("confirmed") or {}).get("illusion") for r in recs.values())
    return {sid for sid, r in recs.items() if r.get("brought")}, illusion


def neutral(top: Path, notes: dict) -> None:
    """Rewrites the truth builds file `top` with every build's moves sorted by id. The store lists used moves first,
    and CG numbers an unshown move by its place in the build, so the store's order would give the answer away."""
    table = json.loads(top.read_text(encoding="utf-8"))
    for species in {note["species"] for note in notes.values() if "species" in note}:
        for build in table[species]:
            build["moves"] = sorted(build["moves"], key=to_id)
    top.write_text(json.dumps(table, ensure_ascii=False), encoding="utf-8")


def true_world(worlds: list[dict], seen: set[str]) -> int | None:
    """The heaviest world whose three hold every Pokemon they brought."""
    fits = [i for i, w in enumerate(worlds) if seen <= {_base(t["mon"]) for t in w.get("three") or []}]
    return max(fits, key=lambda i: worlds[i].get("weight") or 0.0) if fits else None


def window(calls: list[dict], world: int) -> tuple[dict[str, np.ndarray], np.ndarray] | None:
    """(the inputs of the world's earlier requests then its root, oldest first; the scorer's odds at the root)."""
    for call in calls:
        mine = call["world"] == world
        root = np.flatnonzero(mine & call["root"])
        if len(root) != 1:
            continue
        rows = [*np.flatnonzero(mine & call["history"]).tolist()[-(WINDOW - 1) :], int(root[0])]
        return {k: call["obs"][k][rows] for k in INPUTS}, call["odds"][int(root[0])]
    return None


def battle_rows(battle: Path, store: dict, keeper: Keeper, work: Path) -> tuple[list[dict], dict]:
    """(the battle's rows, counts of what was left out and why)."""
    from champions_gym.scorer import ScorerPlayer

    ex = rd.exchanges(battle)
    start = next((e["message"] for e in ex if e["message"].get("type") == "battle_start"), None)
    battle_id = str((start or {}).get("battle"))
    left: dict[str, int] = {}
    asked = clean_turns(battle, ex) if start else []
    seen, illusion = brought(store, battle_id)
    if not asked or not seen or illusion:
        why = "no clean turn" if not asked else "not in the store" if not seen else "illusion"
        return [], {why: 1}
    _, top, told = rv.truth_tables(BUILDS, battle_id, work)
    neutral(top, told)
    brings = work / f"brings-{battle_id}.json"
    preview = [to_id(s) for s in start.get("opp_preview") or []]
    brings.write_text(json.dumps({s: 0.98 if _base(s) in seen else 0.02 for s in preview}), encoding="utf-8")
    name = f"{PLAYER},builds={top.as_posix()},brings={brings.as_posix()}"
    rows = []
    for at in asked:
        keeper.calls.clear()
        server = Server(ScorerPlayer(name, scorer=keeper, seed=0), seed=0)
        messages = rd.prepared(ex, at)
        for m in messages[:-1]:
            server.handle(m)
        keeper.calls.clear()
        reply = server.handle(messages[-1])
        notes = (reply or {}).get("notes") or {}
        worlds = (notes.get("search") or {}).get("worlds") or []
        view = notes.get("view") or {}
        active = next((_base(p["species"]) for p in view.get("opp") or [] if p.get("active")), None)
        w = true_world(worlds, seen)
        events = turn_events(ex, at)
        action = their_action(events, active) if active else None
        held = forced(turns(ex, at), events, active, action) if action else None
        number = action_number(worlds[w], action) if w is not None and action and not held else None
        got = window(keeper.calls, w) if number is not None and w is not None else None
        if got is None:
            why = ("no search: we had one legal order" if not worlds else "no world with their three" if w is None
                   else "their active did not act" if action is None
                   else held or "action not in the world" if number is None else "no root in the batch")  # fmt: skip
            left[why] = left.get(why, 0) + 1
            continue
        obs, odds = got
        if not obs["opp_prior"][-1][number] > 0:
            left["action not offered by the observation"] = left.get("action not offered by the observation", 0) + 1
            continue
        rows.append({"obs": obs, "label": number, "odds": odds, "battle": battle_id,
                     "seq": int(messages[-1].get("seq", -1)), "turn": int(notes.get("turn") or 0),
                     "what": action.get("move") or "switch " + str(action.get("mon"))})  # fmt: skip
    for path in work.glob(f"*{battle_id}*"):
        path.unlink()
    return rows, left


# Every battle, with a cache ---------------------------------------------------------------------------------------
def _made_with() -> str:
    """What every battle's rows depend on besides the battle: this file's VERSION and player, the Champions Gym
    build (another build: another observation), the builds file the worlds start from, and the live scorer (its
    settings and checkpoint: the kept odds and the window's length are its own)."""
    import champions_gym as cg

    scorer = _player()[1]
    h = hashlib.sha256(f"{VERSION}|{PLAYER}|{WINDOW}|{cg.__version__}|".encode())
    h.update(json.dumps({k: scorer.get(k) for k in ("scorer", "scorer_args")}, sort_keys=True, default=str).encode())
    for path in (BUILDS, Path(str((scorer.get("scorer_args") or {}).get("checkpoint") or ""))):
        h.update(hashlib.sha256(path.read_bytes()).digest() if path.is_file() else b"-")
    return h.hexdigest()


_BY_BATTLE: dict[int, dict[str, dict]] = {}  # the store's records by battle, for the store bytes last read


def _records_of(store_bytes: bytes, battle_id: str) -> dict:
    """The store's records of one battle; the store is parsed once per store_bytes, not once per battle."""
    by = _BY_BATTLE.get(id(store_bytes))
    if by is None:
        by = {}
        for k, v in json.loads(store_bytes)["records"].items():
            by.setdefault(k.split("/")[0], {})[k] = v
        _BY_BATTLE.clear()
        _BY_BATTLE[id(store_bytes)] = by
    return by.get(battle_id, {})


def _key(battle: Path, store_bytes: bytes, battle_id: str, made_with: str) -> str:
    h = hashlib.sha256(made_with.encode())
    h.update((battle / "cg-messages.jsonl").read_bytes())
    for path in sorted((battle / "decisions").glob("*.json")):
        h.update(path.read_bytes())
    h.update(json.dumps(_records_of(store_bytes, battle_id), sort_keys=True).encode())
    return h.hexdigest()[:20]


def _pack(rows: list[dict]) -> dict[str, np.ndarray]:
    """Rows as arrays: the windows padded at the front to WINDOW, `length` the real number of requests."""
    out: dict[str, Any] = {k: [] for k in INPUTS}
    for r in rows:
        n = len(r["obs"]["mask"])
        for k in INPUTS:
            a = r["obs"][k]
            out[k].append(np.concatenate([np.zeros((WINDOW - n, *a.shape[1:]), a.dtype), a]))
    packed = {k: np.stack(v) if v else np.zeros((0, WINDOW)) for k, v in out.items()}
    packed["length"] = np.array([len(r["obs"]["mask"]) for r in rows], np.int64)
    packed["label"] = np.array([r["label"] for r in rows], np.int64)
    packed["odds"] = np.stack([r["odds"] for r in rows]) if rows else np.zeros((0, 14))
    packed["meta"] = np.array([json.dumps({k: r[k] for k in ("battle", "seq", "turn", "what")}) for r in rows])
    return packed


def _folders(runs: Path) -> list[Path]:
    folders = sorted(runs.glob("*-run/battle-*"), key=lambda p: (p.parent.name, int(p.name.split("-")[1])))
    return [p for p in folders if (p / "cg-messages.jsonl").is_file() and (p / "battle_id.json").is_file()]


_WORKER: dict[str, Any] = {}


def _start_worker() -> None:
    import torch

    torch.set_num_threads(1)  # many processes side by side: one thread each
    store_bytes = gzip.decompress(STORE.read_bytes())
    _WORKER.update(store_bytes=store_bytes, store=json.loads(store_bytes), made_with=_made_with(),
                   keeper=load_scorer(), tmp=Path(tempfile.mkdtemp()))  # fmt: skip


def _fill(folder: str) -> tuple[str, int | str]:
    """One battle's rows into the cache unless its entry is current: (folder, rows written, or why not)."""
    w, battle = _WORKER, Path(folder)
    battle_id = json.loads((battle / "battle_id.json").read_text(encoding="utf-8")).get("battle_id")
    if not _records_of(w["store_bytes"], battle_id):
        return folder, "not in the store"
    path, key = CACHE / f"{battle_id}.npz", _key(battle, w["store_bytes"], battle_id, w["made_with"])
    if path.is_file():
        try:
            if str(np.load(path, allow_pickle=False)["key"]) == key:
                return folder, "cached"
        except (OSError, ValueError, KeyError):
            pass
    try:
        rows, left = battle_rows(battle, w["store"], w["keeper"], w["tmp"])
    except Exception as error:  # noqa: BLE001  one bad battle must not stop the others; build() reports it again
        return folder, f"error {type(error).__name__}: {error}"
    packed = _pack(rows)
    np.savez_compressed(path, key=key, left=json.dumps(left), **packed)
    return folder, len(packed["label"])


def _newest(folders: list, last: int | None) -> list:
    """The last `last` battle folders; None: all."""
    return folders[-last:] if last else folders


def prefill(workers: int, runs: Path = RUNS, limit: int | None = None, log: Any = print, last: int | None = None) -> dict:
    """Bring the cache up to date in `workers` processes, so build() then only reads it. Counts by outcome."""
    from multiprocessing import Pool

    CACHE.mkdir(parents=True, exist_ok=True)
    folders = [str(p) for p in _newest(_folders(runs)[:limit], last)]
    counts = {"built": 0, "rows": 0, "cached": 0, "not in the store": 0, "errors": 0}
    began = time.time()
    with Pool(workers, initializer=_start_worker) as pool:
        for i, (folder, result) in enumerate(pool.imap_unordered(_fill, folders, chunksize=1), 1):
            if isinstance(result, int):
                counts["built"] += 1
                counts["rows"] += result
            elif result.startswith("error"):
                counts["errors"] += 1
                log(f"{folder}: {result}")
            else:
                counts[result] += 1
            if i % 50 == 0 or i == len(folders):
                log(f"{i}/{len(folders)} battles: {json.dumps(counts)}, {time.time() - began:.0f} s")
    return counts


def build(runs: Path = RUNS, limit: int | None = None, log: Any = print, last: int | None = None) -> tuple[dict[str, np.ndarray], dict]:  # fmt: skip
    """(every clean row of every recorded battle as arrays, the counts): cached battles are read, the others
    replayed. Rows keep the order of the battles."""
    store_bytes = gzip.decompress(STORE.read_bytes())
    store, made_with = json.loads(store_bytes), _made_with()
    CACHE.mkdir(parents=True, exist_ok=True)
    keeper, parts, counts = None, [], {"battles": 0, "battles with rows": 0, "rows": 0, "left out": {}}
    folders = _folders(runs)
    with tempfile.TemporaryDirectory() as tmp:
        for battle in _newest(folders[:limit], last):
            battle_id = json.loads((battle / "battle_id.json").read_text(encoding="utf-8")).get("battle_id")
            if not _records_of(store_bytes, battle_id):
                continue
            path = CACHE / f"{battle_id}.npz"
            key = _key(battle, store_bytes, battle_id, made_with)
            cached = np.load(path, allow_pickle=False) if path.is_file() else None
            if cached is not None and str(cached["key"]) == key:
                packed = {k: cached[k] for k in cached.files if k not in ("key", "left")}
                left = json.loads(str(cached["left"]))
            else:
                keeper = keeper or load_scorer()
                try:
                    rows, left = battle_rows(battle, store, keeper, Path(tmp))
                except Exception as e:  # a battle the replay cannot follow is left out, not cached
                    log(f"{battle.parent.name}/{battle.name}: error {type(e).__name__}: {e}")
                    counts["left out"]["error"] = counts["left out"].get("error", 0) + 1
                    continue
                packed = _pack(rows)
                np.savez_compressed(path, key=key, left=json.dumps(left), **packed)
                log(f"{battle.parent.name}/{battle.name}: {len(packed['label'])} rows {left or ''}")
            counts["battles"] += 1
            counts["battles with rows"] += bool(len(packed["label"]))
            counts["rows"] += len(packed["label"])
            for why, n in left.items():
                counts["left out"][why] = counts["left out"].get(why, 0) + n
            if len(packed["label"]):
                parts.append(packed)
    keys = [*INPUTS, "length", "label", "odds", "meta"]
    return {k: np.concatenate([p[k] for p in parts]) for k in keys} if parts else {}, counts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=RUNS)
    ap.add_argument("--out", type=Path, default=HERE / "data" / "live" / "rows.npz")
    ap.add_argument("--limit", type=int, default=None, help="only the first N battle folders")
    ap.add_argument("--last", type=int, default=None, help="only the last N battle folders")
    ap.add_argument("--workers", type=int, default=1, help="processes rebuilding stale cache entries first (1: none)")
    a = ap.parse_args(argv)
    if a.workers > 1:
        prefill(a.workers, a.runs, a.limit, last=a.last)
    rows, counts = build(a.runs, a.limit, last=a.last)
    if rows:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.out, **rows)
        top1 = float((rows["odds"].argmax(-1) == rows["label"]).mean())
        p = rows["odds"][np.arange(len(rows["label"])), rows["label"]]
        counts["the scorer's top-1 on these rows"] = round(top1, 4)
        counts["its mean odds of what they did"] = round(float(p.mean()), 4)
    print(json.dumps(counts, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""One recorded decision asked again: a live battle's sent messages replayed through a fresh Champions Gym Server up
to one of our requests, and that request answered by a chosen player, or by a set of variants of the live player.

    uv run --inexact --extra torch python tools/replay_decision.py BATTLE (--seq N | --turn T | --request I)
        [--player NAME [--player-args JSON]] [--variants all|LABEL,...] [--out DIR] [--budget-ms 60000] [--seed 0]

BATTLE is a battle folder (output/runs/<run>/battle-N, holding cg-messages.jsonl) or a battle id. The request is
its decision_request `seq`, the first turn request whose live reply was at battle turn T, or the I-th decision
request sent (0 first). Every request before it is sent as a replay with the order the game took (`played`: CG's
live answer; a request a fallback answered is replayed without one and the fallback's events message says what
was played), the three brought go in battle_start.picks (the live preview answer), so the player is asked only
about the chosen request; its earlier requests reach it as observed requests (the scorer's history), as in a
restart (contracts/LIVE.md section 2). With --player, one run of that player; otherwise the variants of
tools/replay_variants.py. Each run writes one JSON (`summarize`), and summary.json lists them side by side.
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

from champions_gym.live import load_player  # noqa: E402
from champions_gym.scorer import ScorerPlayer  # noqa: E402

from pcsa.cg.serve import Server  # noqa: E402
from pcsa.common.clock import precise_now  # noqa: E402

RUNS = REPO / "output" / "runs"
FIELDS = ("world", "root", "history", "between", "ours", "parent", "level")
TOP_THEIRS = 8


# The recorded battle ----------------------------------------------------------------------------------------------
def find_battle(spec: str, runs: Path = RUNS) -> Path:
    """The battle folder: `spec` itself, or the folder whose battle_id.json names the battle id `spec`."""
    path = Path(spec)
    if (path / "cg-messages.jsonl").is_file():
        return path
    for found in sorted(runs.glob("*/battle-*/battle_id.json")):
        if json.loads(found.read_text(encoding="utf-8")).get("battle_id") == spec:
            return found.parent
    raise SystemExit(f"no battle folder or battle id {spec!r} (under {runs})")


def exchanges(battle: Path) -> list[dict]:
    """The sent messages in order, each with the reply received after it (None when none was logged)."""
    out: list[dict] = []
    for line in (battle / "cg-messages.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("dir") == "sent":
            out.append({"at": row.get("at"), "message": row["message"], "reply": None})
        elif row.get("dir") == "received" and out and out[-1]["reply"] is None:
            out[-1]["reply"] = row["message"]
    return out


def requests(ex: list[dict]) -> list[int]:
    """Indices into `ex` of the decision requests."""
    return [i for i, e in enumerate(ex) if e["message"].get("type") == "decision_request"]


def turn_of(e: dict) -> int | None:
    notes = (e.get("reply") or {}).get("notes") or {}
    return notes.get("turn")


def select(ex: list[dict], seq: int | None = None, turn: int | None = None, index: int | None = None) -> int:
    """The index into `ex` of the request asked for: by seq, by battle turn (a turn request first), or by order."""
    reqs = requests(ex)
    if index is not None:
        if not 0 <= index < len(reqs):
            raise SystemExit(f"request {index}: the battle has {len(reqs)} decision requests")
        return reqs[index]
    if seq is not None:
        found = [i for i in reqs if ex[i]["message"].get("seq") == seq and not ex[i]["message"].get("replay")]
    else:
        at = [i for i in reqs if turn_of(ex[i]) == turn]
        found = [i for i in at if ex[i]["message"].get("kind") == "turn"] or at
    if not found:
        raise SystemExit(f"no decision request with {'seq ' + str(seq) if seq is not None else 'turn ' + str(turn)}")
    return found[0]


def fallback_seqs(ex: list[dict]) -> set[int]:
    """The requests a fallback of the controller answered (`fallback` on an events message)."""
    out = set()
    for e in ex:
        found = e["message"].get("fallback")
        for f in found if isinstance(found, list) else [found] if found else []:
            if isinstance(f, dict) and "seq" in f:
                out.add(int(f["seq"]))
    return out


def prepared(ex: list[dict], target: int) -> list[dict]:
    """The messages to send: everything before the target as a replay (picks given, requests played), then the
    target request as a live request."""
    picks = next((e["reply"]["picks"] for e in ex[:target] if e["message"].get("type") == "preview_request"
                  and isinstance(e["reply"], dict) and "picks" in e["reply"]), None)  # fmt: skip
    fell = fallback_seqs(ex[: target + 1])
    out = []
    for e in ex[:target]:
        m = copy.deepcopy(e["message"])
        kind = m.get("type")
        if kind == "battle_start" and picks and not m.get("picks"):
            m["picks"] = list(picks)
        elif kind == "preview_request":
            m["replay"] = True
        elif kind == "decision_request" and "played" not in m:
            order = (e["reply"] or {}).get("order")
            m["replay"] = True
            if order and m.get("seq") not in fell:
                m["played"] = order
        out.append(m)
    last = copy.deepcopy(ex[target]["message"])
    last.pop("replay", None)
    last.pop("played", None)
    return [*out, last]


# The player ----------------------------------------------------------------------------------------------------------
class Recorder:
    """A scorer that hands every batch to the scorer and keeps its position fields and values (as
    tests/network/test_scorer_play.py's Recorder, without the arrays)."""

    def __init__(self, scorer: Any) -> None:
        self.scorer, self.scale, self.info, self.history = scorer, scorer.scale, scorer.info, scorer.history
        self.calls: list[dict[str, Any]] = []

    def score(self, b: Any) -> Any:
        answer = self.scorer.score(b)
        values = answer["values"] if isinstance(answer, dict) else answer[0]
        self.calls.append({
            "call": int(getattr(b, "call", 0) or 0), "offset": int(getattr(b, "offset", 0) or 0),
            "preview": bool(getattr(b, "preview", False)), "values": np.array(values, dtype=np.float64),
            **{k: np.array(getattr(b, k)) for k in FIELDS},
        })  # fmt: skip
        return answer


def make_player(name: str, args: dict | None, seed: int = 0) -> tuple[Any, Recorder | None]:
    """(the player, its scorer's Recorder): lookahead with a scorer is built here around a Recorder; anything else
    as CG's load_player builds it."""
    args = dict(args or {})
    scorer, scorer_args = args.pop("scorer", None), args.pop("scorer_args", None)
    if scorer is None:
        return load_player(name, args or None, seed=seed), None
    for key in ("builds", "brings"):
        if key in args:
            name += ("," if "@" in name else "@") + f"{key}={Path(args.pop(key)).as_posix()}"
    if args:
        raise SystemExit(f"player_args not understood: {sorted(args)}")
    from champions_gym.scorer import load_scorer

    rec = Recorder(load_scorer(scorer, scorer_args))
    return ScorerPlayer(name, scorer=rec, seed=seed), rec


def decide(messages: list[dict], player: Any, rec: Recorder | None = None, seed: int = 0) -> dict:
    """The replies of a fresh Server to `messages`: the last one's reply, the wall time it took, and the problems
    the replay met (an error reply, a replayed request that did not get its played order)."""
    server = Server(player, seed=seed)
    problems = []
    for m in messages[:-1]:
        reply = server.handle(m)
        if isinstance(reply, dict) and "error" in reply:
            problems.append({"type": m.get("type"), "seq": m.get("seq"), "error": reply["error"]})
        elif m.get("played") and isinstance(reply, dict) and reply.get("order") != m["played"]:
            problems.append({"seq": m.get("seq"), "played": m["played"], "replied": reply.get("order")})
    if rec is not None:
        rec.calls.clear()
    start = precise_now()
    reply = server.handle(messages[-1])
    wall = round(1000.0 * (precise_now() - start), 1)
    status = server.session.handle({"type": "status"})
    return {"reply": reply, "wall_ms": wall, "problems": problems, "calls": rec.calls if rec else [],
            "player_status": (status or {}).get("status", {}).get("player_status")}  # fmt: skip


# What a run found ----------------------------------------------------------------------------------------------------
def order_text(order: Any) -> str:
    if not isinstance(order, dict):
        return str(order)
    if order.get("kind") == "switch":
        return f"switch {order.get('mon')}"
    return f"{order.get('move')}{' +mega' if order.get('mega') else ''}"


def their_top(search: dict, n: int = TOP_THEIRS) -> list[dict]:
    """Their likeliest root choices over the worlds: each world's root odds weighted by the world's weight."""
    acc: dict[str, float] = collections.defaultdict(float)
    total = 0.0
    for w in search.get("worlds") or []:
        odds, theirs = w.get("odds"), w.get("theirs") or []
        if not odds:
            continue
        total += float(w.get("weight") or 0.0)
        for order, p in zip(theirs, odds, strict=False):
            acc[order_text(order)] += float(w.get("weight") or 0.0) * float(p)
    ranked = sorted(acc.items(), key=lambda kv: -kv[1])[:n]
    return [{"order": k, "odds": round(v / total, 4)} for k, v in ranked] if total else []


def option_values(calls: list[dict], search: dict) -> list[dict]:
    """Per searched action of ours: the scorer's values of the leaves of its lines, per level (the level-1 leaves
    of call 1 by their `ours`, a deeper leaf by its `parent`'s action), unweighted means over every world."""
    actions = search.get("actions") or []
    option: dict[int, int] = {}
    values: dict[int, dict[int, list[float]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for c in calls:
        if c["preview"]:
            continue
        leaf = (c["root"] == 0) & (c["history"] == 0) & (c["between"] == 0)
        for i in np.flatnonzero(leaf).tolist():
            o = int(c["ours"][i]) if c["call"] <= 1 else option.get(int(c["parent"][i]), -1)
            option[c["offset"] + i] = o
            values[o][max(c["call"], 1)].append(float(c["values"][i]))
    out = []
    for o, a in enumerate(actions):
        levels = {str(lv): {"n": len(v), "mean": round(float(np.mean(v)), 4)} for lv, v in sorted(values[o].items())}
        deepest = max(values[o]) if values[o] else None
        out.append({"action": a.get("action"), "order": order_text(a.get("order")), "levels": levels,
                    "deepest_mean": levels[str(deepest)]["mean"] if deepest else None})  # fmt: skip
    return out


def worlds_brief(search: dict) -> list[dict]:
    return [{"id": w.get("id"), "weight": w.get("weight"),
             "three": [f"{m.get('mon')}:{m.get('item')}:{m.get('build')}" for m in w.get("three") or []]}
            for w in search.get("worlds") or []]  # fmt: skip


def summarize(run: dict, label: str, name: str, args: dict | None) -> dict:
    """One run's record: the answer, every action's score, the closed actions, depth and budget, their top root
    choices, per option the scorer's leaf values, the worlds in brief, and the full notes.search."""
    reply = run["reply"] if isinstance(run["reply"], dict) else {}
    notes = reply.get("notes") or {}
    search = notes.get("search") or {}
    scorer = search.get("scorer") or {}
    keep = ("calls", "positions", "level_positions", "level_expanded", "depth_reached", "budget_stopped", "value")
    return {
        "label": label, "player": name, "player_args": args, "order": reply.get("order"),
        "answer": order_text(reply["order"]) if reply.get("order") else "no answer", "action": notes.get("action"), "error": reply.get("error"),
        "chosen": search.get("chosen"), "answered_by": search.get("answered_by"), "reason": search.get("reason"),
        "actions": [{"action": a.get("action"), "order": order_text(a.get("order")), "score": a.get("score")}
                    for a in search.get("actions") or []],
        "kept": scorer.get("kept"), "closed": search.get("closed"), "depth": search.get("depth"),
        "depth_reached": scorer.get("depth_reached"), "budget": search.get("budget"), "ms": search.get("ms"),
        "wall_ms": run["wall_ms"], "world_count": search.get("world_count"),
        "scorer": {k: scorer.get(k) for k in keep} if scorer else None,
        "their_top": their_top(search), "option_values": option_values(run["calls"], search),
        "worlds": worlds_brief(search), "replay_problems": run["problems"],
        "player_status": {k: (run.get("player_status") or {}).get(k) for k in ("scorer_errors", "fallback")},
        "search": search,
    }  # fmt: skip


def compare(found: dict, live: dict | None) -> dict:
    """How close a run is to the live reply: the same answer, the largest score difference, the same closed."""
    search = ((live or {}).get("notes") or {}).get("search") or {}
    live_scores = {a.get("action"): a.get("score") for a in search.get("actions") or []}
    ours = {a["action"]: a["score"] for a in found["actions"]}
    shared = [a for a in ours if a in live_scores and ours[a] is not None and live_scores[a] is not None]
    return {"live_answer": order_text((live or {}).get("order")), "same_answer": found["order"] == (live or {}).get("order"),
            "same_actions": sorted(ours) == sorted(live_scores),
            "max_score_diff": max((abs(ours[a] - live_scores[a]) for a in shared), default=None),
            "same_closed": found["closed"] == search.get("closed"), "live_depth": search.get("depth"),
            "live_depth_reached": (search.get("scorer") or {}).get("depth_reached"),
            "live_budget": search.get("budget"), "live_ms": search.get("ms")}  # fmt: skip


# Running -------------------------------------------------------------------------------------------------------------
def run_one(messages: list[dict], label: str, name: str, args: dict | None, seed: int = 0) -> dict:
    """One variant's record; a player CG refuses to build is a record with the refusal as its error."""
    try:
        player, rec = make_player(name, args, seed=seed)
    except Exception as error:
        reply = {"error": f"{type(error).__name__}: {error}"}
        refused = {"reply": reply, "wall_ms": None, "problems": [], "calls": []}
        return summarize(refused, label, name, args)
    return summarize(decide(messages, player, rec, seed=seed), label, name, args)


def write(out: Path, label: str, record: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{label}.json").write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")


def line(record: dict) -> str:
    scores = " ".join(f"{a['order']}={a['score']:.3f}" for a in record["actions"] if a["score"] is not None)
    c = record.get("vs_live") or {}
    return (f"{record['label']:<14} {record['answer']:<22} depth {record['depth_reached']}/{record['depth']} "
            f"{record['ms']} ms  same={c.get('same_answer')} diff={c.get('max_score_diff')}  {scores}")  # fmt: skip


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("battle", help="a battle folder or a battle id")
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--seq", type=int, help="the decision_request seq")
    which.add_argument("--turn", type=int, help="the first turn request at this battle turn")
    which.add_argument("--request", type=int, help="the I-th decision request sent (0 first)")
    ap.add_argument("--player", help="one run with this player (a name with options), instead of the variants")
    ap.add_argument("--player-args", default=None, help="JSON player_args for --player")
    ap.add_argument("--variants", default="all", help="'all' or labels joined by commas (tools/replay_variants.py)")
    ap.add_argument("--out", default=None, help="JSON folder (default: output/replay/<run>-<battle>-seqN)")
    ap.add_argument("--budget-ms", type=int, default=60000, help="budget_ms of the sweep variants (not live's)")
    ap.add_argument("--seed", type=int, default=0)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    battle = find_battle(a.battle)
    ex = exchanges(battle)
    target = select(ex, a.seq, a.turn, a.request)
    messages, live = prepared(ex, target), ex[target]["reply"]
    seq = ex[target]["message"].get("seq")
    out = Path(a.out) if a.out else REPO / "output" / "replay" / f"{battle.parent.name}-{battle.name}-seq{seq}"
    if a.player:
        runs = [("player", a.player, json.loads(a.player_args) if a.player_args else None)]
    else:
        import replay_variants

        runs = replay_variants.variants(battle, ex, out, a.variants, a.budget_ms)
    summary = []
    for label, name, args in runs:
        record = run_one(messages, label, name, args, seed=a.seed)
        record.update(battle=str(battle), seq=seq, turn=turn_of(ex[target]), vs_live=compare(record, live))
        write(out, label, record)
        print(line(record), flush=True)
        summary.append({k: record[k] for k in ("label", "answer", "actions", "closed", "depth", "depth_reached",
                                               "ms", "wall_ms", "their_top", "vs_live")})  # fmt: skip
    write(out, "summary", {"battle": str(battle), "seq": seq, "turn": turn_of(ex[target]), "runs": summary})
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""The variants tools/replay_decision.py asks a recorded request under: the live player of config/agent.yaml and
changes of one thing each. Labels:

- live: cg.player and cg.player_args exactly (on the installed Champions Gym);
- dev10-like: live with keepswitches=0;
- dev10-options: live with every 0.9.0.dev11 option that changes the search off (keepswitches, berry, sash, clause);
- asplayed: the player the run started with (its cg-start.json status) with the 0.9.0.dev11 options that change
  the search off (keepswitches=0, berry=0, sash=0, clause=0) and the builds and brings files as committed before
  the battle began (git): the closest this build gets to the live answer of a 0.9.0.dev10 run;
- depth-1..depth-4, blend-0.0/0.5/0.8/1.0, worlds-5/24/64: live with that option and the sweep's budget_ms;
- truth: live with a builds file whose entries for the battle's opposing Pokemon are only their reviewed builds
  (assets/sets/builds_md.json, every alternative, its share as the count), the other species as in
  assets/sets/lookahead_builds.json;
- truth-top: the same with only the highest-share build of each (one build: the closest to an oracle a live
  Session has, since oracle=1 falls back silently where there is no truth);
- oracle: live with oracle=1 (to show what it does in a live Session);
- scorer-off: lookahead's built-in reward, same depth and worlds, no scorer and no scorer-only option.
Every variant but live, dev10-like, dev10-options and asplayed has budget_ms set to the sweep's budget (repeatable: nothing cut).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from builds_common import Lex, load_store, to_teams_set
from builds_export import apportion, checked

from pcsa.cg import startup
from pcsa.common.config import load_config
from pcsa.common.paths import repo_root

ROOT = repo_root()
BUILDS = "assets/sets/lookahead_builds.json"
BRINGS = "assets/sets/lookahead_brings.json"
DEV11_OFF = {"keepswitches": "0", "berry": "0", "sash": "0", "clause": "0"}
SCORER_ONLY = ("blend", "rootkeep", "keeptheirs", "mass", "keepours", "keepswitches", "keepourswitches", "threads",
               "cache", "budget_ms", "previewscorer", "previewms", "previewdraws", "previewplayouts", "previewturns",
               "rowsfirst")  # fmt: skip
LABELS = ("live", "dev10-like", "dev10-options", "asplayed", "depth-1", "depth-2", "depth-3", "depth-4", "blend-0.0", "blend-0.5",
          "blend-0.8", "blend-1.0", "worlds-5", "worlds-24", "worlds-64", "truth", "truth-top", "oracle",
          "scorer-off")  # fmt: skip


def options(name: str) -> tuple[str, dict[str, str]]:
    base, _, rest = name.partition("@")
    return base, dict(o.split("=", 1) for o in rest.split(",") if o)


def with_options(name: str, drop: tuple[str, ...] = (), **changes: object) -> str:
    """The player name with options changed (in place, or added at the end) and `drop` removed."""
    base, opts = options(name)
    opts = {k: v for k, v in opts.items() if k not in drop}
    opts.update({k: str(v) for k, v in changes.items()})
    return base + ("@" + ",".join(f"{k}={v}" for k, v in opts.items()) if opts else "")


def live_player() -> tuple[str, dict]:
    """config/agent.yaml's cg.player and cg.player_args, the files resolved as a run resolves them."""
    cfg = startup.resolved(load_config(ROOT / "config" / "agent.yaml", environ={}).agent.cg)
    return str(cfg.player), json.loads(json.dumps(cfg.player_args))


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                          check=True).stdout  # fmt: skip


def committed(path: str, before: str, out: Path) -> tuple[Path, str]:
    """(a copy of `path` as committed last before `before`, that commit) in `out`."""
    rev = git("log", "-1", "--format=%h", f"--before={before}", "--", path).strip()
    if not rev:
        raise SystemExit(f"no commit of {path} before {before}")
    copy = out / f"{Path(path).stem}-{rev}.json"
    copy.write_text(git("show", f"{rev}:{path}"), encoding="utf-8")
    return copy, rev


def played_player(battle: Path) -> str | None:
    """The player the battle's run started with (cg-start.json), its builds and brings options left out."""
    start = battle.parent / "cg-start.json"
    if not start.is_file():
        return None
    name = (json.loads(start.read_text(encoding="utf-8")).get("status") or {}).get("player")
    return with_options(name, drop=("builds", "brings")) if name else None


def truth_tables(base: Path, battle_id: str, out: Path) -> tuple[Path, Path, dict]:
    """(the truth builds file, the truth-top one, what each holds per Pokemon): `base` with the entry of every
    opposing Pokemon of the battle replaced by its reviewed builds (counts from the shares, 100 in all), or by
    its highest-share build alone."""
    table = json.loads(base.read_text(encoding="utf-8"))
    records = {k.split("/", 1)[1]: r for k, r in load_store()["records"].items() if k.startswith(battle_id + "/")}
    if not records:
        raise SystemExit(f"no reviewed builds of battle {battle_id} in the store")
    full, top, notes, lex = dict(table), dict(table), {}, Lex()
    for sid, rec in sorted(records.items()):
        builds = rec.get("builds") or []
        norm, dropped = checked(builds, lex, [f"{sid} build {i}" for i in range(len(builds))])
        ok = [(b, n) for b, n in zip(builds, norm, strict=True) if n is not None]
        if not ok:
            notes[sid] = {"kept": "the live file's entry", "dropped": dropped}
            continue
        counts = apportion([float(b["share"]) for b, _ in ok], 100)
        sets = [{**to_teams_set(n, gender=False), "count": c} for (_, n), c in zip(ok, counts, strict=True) if c]
        species = sets[0]["species"]
        best = max(range(len(ok)), key=lambda i: float(ok[i][0]["share"]))
        full[species] = sets
        top[species] = [{**to_teams_set(ok[best][1], gender=False), "count": 1}]
        notes[sid] = {"species": species, "brought": rec.get("brought"), "live_entries": len(table.get(species, [])),
                      "builds": [{"count": s["count"], "item": s["item"], "ability": s["ability"],
                                  "nature": s["nature"], "moves": s["moves"]} for s in sets],
                      "confirmed": rec.get("confirmed"), "dropped": dropped}  # fmt: skip
    paths = out / f"truth-{battle_id}.json", out / f"truth-top-{battle_id}.json"
    for path, data in zip(paths, (full, top), strict=True):
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    (out / f"truth-{battle_id}-notes.json").write_text(json.dumps(notes, indent=1, ensure_ascii=False), "utf-8")
    return paths[0], paths[1], notes


def sweep(name: str, args: dict, budget: int) -> list[tuple[str, str, dict]]:
    """depth, blend and worlds variants of the live player, with budget_ms `budget`."""
    out = [(f"depth-{d}", with_options(name, depth=d, budget_ms=budget), args) for d in (1, 2, 3, 4)]
    out += [(f"blend-{b}", with_options(name, blend=b, budget_ms=budget), args) for b in ("0.0", "0.5", "0.8", "1.0")]
    out += [(f"worlds-{w}", with_options(name, worlds=w, budget_ms=budget), args) for w in (5, 24, 64)]
    return out


def asplayed(battle: Path, ex: list[dict], out: Path, args: dict) -> tuple[str, str, dict] | None:
    """The run's own player with the dev11 search changes off, the files committed before the battle began."""
    name = played_player(battle)
    if name is None:
        return None
    begun = str(ex[0].get("at") or "").replace("T", " ")[:19]
    builds, rev = committed(BUILDS, begun, out)
    brings, _ = committed(BRINGS, begun, out)
    played = {**args, "builds": builds.as_posix(), "brings": brings.as_posix()}
    print(f"asplayed: {name} with the files of {rev} (before {begun})", flush=True)
    return "asplayed", with_options(name, **DEV11_OFF), played


def variants(battle: Path, ex: list[dict], out: Path, wanted: str, budget: int) -> list[tuple[str, str, dict]]:
    """(label, player name, player_args) of every variant asked for ('all' or labels joined by commas)."""
    labels = LABELS if wanted == "all" else tuple(wanted.split(","))
    unknown = set(labels) - set(LABELS)
    if unknown:
        raise SystemExit(f"unknown variants {sorted(unknown)}; known: {', '.join(LABELS)}")
    out.mkdir(parents=True, exist_ok=True)
    name, args = live_player()
    runs = [("live", name, args), ("dev10-like", with_options(name, keepswitches=0), args),
            ("dev10-options", with_options(name, **DEV11_OFF), args)]  # fmt: skip
    if "asplayed" in labels:
        found = asplayed(battle, ex, out, args)
        runs += [found] if found else []
    runs += sweep(name, args, budget)
    if {"truth", "truth-top"} & set(labels):
        bid = str(ex[0]["message"].get("battle"))
        full, top, _ = truth_tables(ROOT / BUILDS, bid, out)  # the live args carry no builds file
        runs += [("truth", with_options(name, budget_ms=budget), {**args, "builds": full.as_posix()}),
                 ("truth-top", with_options(name, budget_ms=budget), {**args, "builds": top.as_posix()})]  # fmt: skip
    runs.append(("oracle", with_options(name, oracle=1, budget_ms=budget), args))
    plain = {k: v for k, v in args.items() if k in ("builds", "brings")}
    runs.append(("scorer-off", with_options(name, drop=SCORER_ONLY), plain))
    return [r for r in runs if r[0] in labels]

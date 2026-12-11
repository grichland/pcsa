"""Train the network: a league of its own snapshots, evaluated against the gym's scripted players.

    python train.py                     start from the most trained network in ..\\assets\\models, as run "league";
                                        if that run exists already, go on after its last finished iteration
    python train.py --name b            another run
    python train.py --start <file.pt>   another starting network
    python train.py --iterations 500    how far to go (also when going on)

Every iteration: 9,000 games of the learner against its kept snapshots (more games against the ones it loses to),
then a PPO update. Every 10 iterations: a new snapshot, a kept checkpoint and 300 greedy games against every scripted
player, with true and with heuristic builds. Each setting of trainer.league.LeagueConfig is a flag (--games,
--collectors, --lr, ...); when a run goes on, a flag named here replaces the run's saved setting.

Games are played with the teams pcsa met on the Reg M-D ladder alone (--teams ladder, trainer/data/seen_teams.json);
--teams seen adds the gym's pool (with --seen-share), --teams pool is the pool alone. To move a run made before this
default onto the ladder teams: python train.py --teams ladder (its seen_share goes to 0 with it).

Writes runs/<name>/ (config.json, metrics.jsonl, last.pt, league.json, snapshot-*.pt, iter-*.pt) and the games of
every iteration under data/<name>/iter-*/. To pass a network on, copy an iter-*.pt into ..\\assets\\models.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from trainer import league, train  # noqa: E402

MODELS = HERE.parent / "assets" / "models"


def pairs(text: str) -> tuple:
    out = []
    for part in filter(None, text.split(",")):
        name, _, w = part.partition("=")
        out.append((name.strip(), float(w) if w else 1.0))
    return tuple(out)


def named(d) -> set:
    """The settings given on this command line."""
    given = {a.split("=")[0] for a in sys.argv[1:]}
    return {f.name for f in fields(d) if given & {f"--{f.name}", f"--{f.name.replace('_', '-')}"}}


def resumed(args: argparse.Namespace, saved: dict, given: set) -> dict:
    """Puts a run's saved settings in `args`, except the length and the ones `given` on this command line; returns
    {setting: [saved, new]} for the given ones that differ. --teams other than "seen" without --seen-share also sets
    seen_share to 0, as a share of the pool's file means nothing once the run leaves that file."""
    changed = {}
    for f in fields(league.LeagueConfig):
        if f.name in ("iterations", "loss"):
            continue
        if f.name not in saved:  # a setting newer than the run
            if f.name in given:
                changed[f.name] = [None, getattr(args, f.name)]
            continue
        v = saved[f.name]
        v = tuple(tuple(x) if isinstance(x, list) else x for x in v) if isinstance(v, list) else v
        reset = f.name == "seen_share" and f.name not in given and "teams" in given and args.teams != "seen"
        if reset:
            args.seen_share = 0.0
        if (f.name in given or reset) and getattr(args, f.name) != v:
            changed[f.name] = [saved[f.name], getattr(args, f.name)]
        else:
            setattr(args, f.name, v)
    return changed


def main() -> None:
    d = league.LeagueConfig()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="league")
    ap.add_argument("--start", default=None, help="the network to start from; default: the most trained one in assets/models")
    for f in fields(d):
        v = getattr(d, f.name)
        if isinstance(v, bool):
            ap.add_argument(f"--{f.name.replace('_', '-')}", type=lambda s: s.lower() in ("1", "true", "yes"), default=v)
        elif isinstance(v, (int, float)):
            ap.add_argument(f"--{f.name.replace('_', '-')}", type=type(v), default=v)
        elif f.name in ("builtin", "finishers"):
            ap.add_argument(f"--{f.name}", type=pairs, default=v)
        elif f.name == "eval_opponents":
            ap.add_argument("--eval-opponents", type=lambda s: tuple(filter(None, s.split(","))), default=v)
        elif isinstance(v, str):  # --teams ladder | seen | pool | <teams file>
            ap.add_argument(f"--{f.name.replace('_', '-')}", default=v)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = HERE / "runs" / args.name
    resume = (out / "league.json").exists()
    if resume:
        if args.start:
            raise SystemExit(f"{out} holds a run already: leave --start out to go on with it, or give another --name")
        config = json.loads((out / "config.json").read_text(encoding="utf-8"))
        saved, start, base = config["league"], out / "last.pt", int(config.get("base", 0))
        changed = resumed(args, saved, named(d))
        if changed:  # kept with the run, so it goes on with them next time too
            after = json.loads((out / "league.json").read_text(encoding="utf-8"))["iteration"]
            config["league"].update({k: new for k, (_, new) in changed.items()})
            config.setdefault("changes", []).append({"after_iteration": after, "settings": changed})
            (out / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
            print(f"settings changed after iteration {after}: {changed}")
    else:
        start = Path(args.start) if args.start else train.latest(MODELS)
        if start is None:
            raise SystemExit(f"no network for this gym's layout in {MODELS}: give --start <file.pt>")
    cfg = league.LeagueConfig(**{f.name: getattr(args, f.name) for f in fields(d) if f.name != "loss"})
    net, ck = train.load(start, args.device)
    if not resume:
        base = train.trained(ck)
    print(f"{'going on with' if resume else 'new'} run {args.name}: from {start} ({train.trained(ck)} iterations of training behind it); "
          f"{net.describe()['parameters']} parameters on {args.device}")  # fmt: skip
    print(json.dumps({k: v for k, v in vars(args).items() if k not in ("name", "start")}, default=str))
    history = league.run(net, cfg, out, HERE / "data" / args.name, args.device, resume=resume, base=base, origin=start.name)
    evals = [(h["iteration"], {k: v["win_rate"] for k, v in h["eval"].items()}) for h in history if "eval" in h]
    print(json.dumps({"iterations": cfg.iterations, "evaluations": evals}, indent=1))


if __name__ == "__main__":
    main()

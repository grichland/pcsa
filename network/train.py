"""Train the network: a league of its own snapshots, evaluated against the gym's scripted players.

    python train.py [--name b] [--start <file.pt>|scratch] [--iterations 500] [--teams ladder|seen|pool]

Each trainer.league.LeagueConfig setting is a flag; an existing run goes on after its last iteration, flags given
replacing its saved settings. Writes runs/<name>/ and the games under data/<name>/."""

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


def checkpoints(text: str) -> tuple:
    """ "name=file.pt,..." -> ((name, absolute path), ...)."""
    out = []
    for part in filter(None, text.split(",")):
        name, eq, path = part.partition("=")
        if not eq or not name.strip() or not path.strip():
            raise argparse.ArgumentTypeError(f"{part!r}: give name=file.pt")
        out.append((name.strip(), str(Path(path.strip()).resolve())))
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


def note_change(out: Path, settings: dict, league_settings: dict | None = None, model: dict | None = None) -> int:
    """Records in the run's config.json that `settings` changed after its last iteration, updating its league
    settings and replacing its model description when given. -> that iteration."""
    after = json.loads((out / "league.json").read_text(encoding="utf-8"))["iteration"]
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    config["league"].update(league_settings or {})
    if model is not None:
        config["model"] = model
    config.setdefault("changes", []).append({"after_iteration": after, "settings": settings})
    (out / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    return after


def main() -> None:
    d = league.LeagueConfig()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="league")
    ap.add_argument("--start", default=None, help="the network to start from; default: the most trained one in assets/models; "
                    "scratch: random weights, built like that one")  # fmt: skip
    for f in fields(d):
        v = getattr(d, f.name)
        if isinstance(v, bool):
            ap.add_argument(f"--{f.name.replace('_', '-')}", type=lambda s: s.lower() in ("1", "true", "yes"), default=v)
        elif isinstance(v, (int, float)):
            ap.add_argument(f"--{f.name.replace('_', '-')}", type=type(v), default=v)
        elif f.name in ("builtin", "finishers"):
            ap.add_argument(f"--{f.name}", type=pairs, default=v)
        elif f.name == "fixed":
            ap.add_argument("--fixed", type=checkpoints, default=v)
        elif f.name == "exploiter":
            ap.add_argument("--exploiter", type=lambda s: str(Path(s).resolve()) if s else "", default=v)
        elif f.name == "eval_opponents":
            ap.add_argument("--eval-opponents", type=lambda s: tuple(filter(None, s.split(","))), default=v)
        elif isinstance(v, str):  # --teams ladder | seen | pool | <teams file>
            ap.add_argument(f"--{f.name.replace('_', '-')}", default=v)
    ap.add_argument("--arch", type=train.arch, default={}, help="with --start scratch: network settings changed from the "
                    "default network's, e.g. d=128,heads=8,window=32,emb_move=48,matchups=1 (enc_hidden as 256/128); "
                    "going on with a run: attention=sliding|rolling only, the weights kept")  # fmt: skip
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
            after = note_change(out, changed, league_settings={k: new for k, (_, new) in changed.items()})
            print(f"settings changed after iteration {after}: {changed}")
    scratch = not resume and args.start == "scratch"
    if args.arch and not scratch and not (resume and set(args.arch) == {"attention"}):
        raise SystemExit("--arch is for a new run with --start scratch, or attention=... alone going on with a run")
    if not resume:
        start = Path(args.start) if args.start and not scratch else train.latest(MODELS)
        if start is None:
            raise SystemExit(f"no network for this gym's layout in {MODELS}: give --start <file.pt>")
    cfg = league.LeagueConfig(**{f.name: getattr(args, f.name) for f in fields(d) if f.name != "loss"})
    net, ck = train.fresh(start, args.device, args.seed, args.arch) if scratch else train.load(start, args.device)
    if resume and args.arch and net.cfg.attention != args.arch["attention"]:  # the run's next checkpoints carry it
        old, net = net.cfg.attention, train.rebuilt(net, args.arch)
        after = note_change(out, {"attention": [old, net.cfg.attention]}, model=net.describe())
        print(f"network changed after iteration {after}: attention {old} -> {net.cfg.attention}")
    if not resume:
        base = train.trained(ck)
    where = f"from scratch (random weights, built like {start}{' but ' + str(args.arch) if args.arch else ''})" if scratch else f"from {start}"
    print(f"{'going on with' if resume else 'new'} run {args.name}: {where} ({train.trained(ck)} iterations of training behind it); "
          f"{net.describe()['parameters']} parameters on {args.device}")  # fmt: skip
    print(json.dumps({k: v for k, v in vars(args).items() if k not in ("name", "start", "arch")}, default=str))
    origin = f"scratch:{start.name}" if scratch else start.name
    history = league.run(net, cfg, out, HERE / "data" / args.name, args.device, resume=resume, base=base, origin=origin)
    evals = [(h["iteration"], {k: v["win_rate"] for k, v in h["eval"].items()}) for h in history if "eval" in h]
    print(json.dumps({"iterations": cfg.iterations, "evaluations": evals}, indent=1))


if __name__ == "__main__":
    main()

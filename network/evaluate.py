"""A network against the gym's scripted players, with true builds and with heuristic builds.

    python evaluate.py                                  the most trained network in ..\\assets\\models, every scripted player
    python evaluate.py --checkpoint runs\\league\\last.pt --opponents tower,lookahead --games 300

Each line gives the win rate and its margin sqrt(p(1-p)/n). Results are appended to output/evaluate.jsonl.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

import champions_gym as cg

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from trainer import evaluate, train  # noqa: E402

MODELS = HERE.parent / "assets" / "models"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=None, help="default: the most trained network in assets/models")
    ap.add_argument("--opponents", default=",".join(cg.BUILTIN_PLAYERS))
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--builds", default="true,heuristic")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time-limit", type=float, default=120.0, help="seconds per line; the games finished by then are reported")
    args = ap.parse_args()
    path = Path(args.checkpoint) if args.checkpoint else train.latest(MODELS)
    if path is None:
        raise SystemExit(f"no network for this gym's layout in {MODELS}: give --checkpoint <file.pt>")
    net, ck = train.load(path, args.device)
    print(f"{path} ({train.trained(ck)} iterations of training)")
    out = HERE / "output" / "evaluate.jsonl"
    out.parent.mkdir(exist_ok=True)
    for opponent in args.opponents.split(","):
        for b in args.builds.split(","):
            line = evaluate.play(net, opponent, args.games, b, args.device, args.seed, threads=args.threads, time_limit_s=args.time_limit)
            line.update(checkpoint=str(path), t=round(time.time()))
            with open(out, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(line, default=str) + "\n")
            print(f"{opponent:26s} {b:9s} {line['win_rate']:.3f} +- {line['margin']:.3f}  ({line['games']} games, {line['seconds']} s)")


if __name__ == "__main__":
    main()

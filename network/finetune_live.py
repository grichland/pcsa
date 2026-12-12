"""Tune the network's opponent-action head on what real opponents did in pcsa's live battles.

    python finetune_live.py                      from the live player's network (config\\agent.yaml)
    python finetune_live.py --start <file.pt>    another starting network
    python finetune_live.py --target 0.9 --patience 15 --max-epochs 300 --lr 3e-3 --smooth 0.05

The rows are built at training time by live_rows.build(): every clean turn decision of every recorded Reg M-D
battle, with the action their active Pokemon then took. Only the loss on that action trains (cross-entropy on
`opp_scores`, smoothed by `--smooth` over their possible actions so the odds do not go to 1); there is no held-out
set, and training stops once the network names what they did in `--target` of the rows (the owner, 7 Dec 2026:
overfit most of the way), or when that share has not risen for `--patience` epochs: the network kept is then the
best one. Only `opp_query` trains (`--train query`), the part nothing but their odds reads, so the value and the
matrix are exactly the starting network's. Our own policy still moves, since it weighs the matrix by their odds:
every epoch reports how often its first action and its first two change against the starting network. `opp_query`
alone is small (6,240 numbers) and learns slowly: at `--lr 3e-4`, which fitted the three nets of `--train head` in 39
epochs, it named 53.8% of 2,286 rows after 40 epochs (51.0% at the start); at the default 3e-3, 89.7% at epoch 207.

Runs on the GPU, held to `--gpu-share` of its memory (default 0.5) and to small batches: about 2,500 rows need no
more. Writes assets\\models\\<start>-live-<rows>.pt and runs\\live\\<that name>.json (the counts, the settings, the
numbers before and after, and every epoch).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import live_rows  # noqa: E402
from trainer import train  # noqa: E402

from pcsa.network.scorer import checkpoint as ckpt  # noqa: E402
from pcsa.network.scorer import model  # noqa: E402
from pcsa.network.scorer.contract import INPUTS, REAL_ACTIONS  # noqa: E402

MODELS = HERE.parent / "assets" / "models"


def batches(rows: dict, order: np.ndarray, size: int):
    """(inputs of whole windows, seq [G, L], the rows' labels) for windows of one length at a time."""
    for length in np.unique(rows["length"][order]):
        at = order[rows["length"][order] == length]
        for i in range(0, len(at), size):
            part = at[i : i + size]
            obs = {k: rows[k][part][:, live_rows.WINDOW - length :].reshape(-1, *rows[k].shape[2:]) for k in INPUTS}
            yield obs, torch.arange(len(part) * int(length)).view(len(part), int(length)), rows["label"][part]


def forward(net: model.Net, obs: dict, seq: torch.Tensor, device: str) -> dict:
    """The network's answers at the last request of every window: their actions' log-odds, the value, the matrix's
    real 11 by 11 cells (the rest is padding, always 0), our policy `pi` with the actions it is over (`legal`)."""
    need = torch.zeros(seq.numel(), dtype=torch.bool, device=device)
    need[seq[:, -1]] = True
    out = net(model.inputs(obs, device), seq=seq.to(device), need=need)
    got = {k: out[k][seq[:, -1].to(device)] for k in ("opp_scores", "value", "matrix", "pi", "legal")}
    return {**got, "matrix": got["matrix"][:, :REAL_ACTIONS, :REAL_ACTIONS]}


def named(logp: torch.Tensor, y: torch.Tensor, smooth: float) -> torch.Tensor:
    """The cross-entropy of what they did, its target `smooth` spread evenly over their possible actions."""
    low = logp.clamp_min(-20.0)
    possible = torch.isfinite(logp)  # -inf where the observation rules an action out
    spread = (low * possible).sum(-1) / possible.sum(-1).clamp_min(1)
    return -((1.0 - smooth) * low.gather(1, y[:, None])[:, 0] + smooth * spread).mean()


@torch.no_grad()
def measure(net: model.Net, rows: dict, device: str, size: int) -> dict:
    """How well the network names what they did: top-1, top-3 (among its three likeliest), the mean odds it gave it,
    the mean log-loss."""
    net.eval()
    hit, hit3, odds, loss, n = 0.0, 0.0, 0.0, 0.0, len(rows["label"])
    for obs, seq, label in batches(rows, np.arange(n), size):
        logp = forward(net, obs, seq, device)["opp_scores"]
        y = torch.as_tensor(label, device=device)
        mine = logp.gather(1, y[:, None])[:, 0]
        hit += float((logp.argmax(-1) == y).sum())
        hit3 += float((logp.topk(min(3, logp.shape[-1]), -1).indices == y[:, None]).any(-1).sum())
        odds += float(mine.exp().sum())
        loss += float(-mine.clamp_min(-20.0).sum())
    return {"top1": round(hit / n, 4), "top3": round(hit3 / n, 4), "odds": round(odds / n, 4), "loss": round(loss / n, 4)}


# What trains. The value reads none of the opponent's action nets, so "query" and "head" leave it exactly where it
# was; the matrix reads opp_move and opp_switch, so only "query" leaves the matrix untouched too. The first tuning
# was "head": its matrix alone changed our own first action in 12% of the rows. The opponent's odds cannot be given
# copies of opp_move and opp_switch of their own here: the scorer (heads.py) and the saved format have one of each,
# read by the odds and the matrix alike. Nor is it needed: "query" alone names 89.7% of the rows.
PARTS = {"query": ("opp_query",), "head": ("opp_query", "opp_move", "opp_switch"), "all": ()}


@torch.no_grad()
def moved(net: model.Net, before: model.Net, rows: dict, device: str, size: int) -> dict:
    """How far the network is from the starting one on the rows: the value, the matrix (mean over its real cells),
    and our policy, which is what the scorer hands Champions Gym as `ours`: the share of rows where its first action
    changed, and, of the rows with more than two legal actions, where its first two did."""
    net.eval()
    dv, dm, signs, top, top2, wide, n = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, len(rows["label"])
    for obs, seq, _ in batches(rows, np.arange(n), size):
        now, was = forward(net, obs, seq, device), forward(before, obs, seq, device)
        dv += float((now["value"] - was["value"]).abs().sum())
        dm += float((now["matrix"] - was["matrix"]).abs().mean((1, 2)).sum())
        signs += float(((now["value"] > 0) != (was["value"] > 0)).sum())
        first = [x["pi"].topk(2, -1).indices.sort(-1).values for x in (now, was)]
        many = was["legal"].sum(-1) > 2
        top += float((now["pi"].argmax(-1) != was["pi"].argmax(-1)).sum())
        top2 += float(((first[0] != first[1]).any(-1) & many).sum())
        wide += float(many.sum())
    return {"value_moved": round(dv / n, 4), "value_sign_flips": round(signs / n, 4), "matrix_moved": round(dm / n, 4),
            "policy_top_flips": round(top / n, 4), "policy_top2_flips": round(top2 / max(wide, 1.0), 4)}  # fmt: skip


def split(rows: dict, share: float) -> tuple[dict, dict | None]:
    """(training rows, held-out rows): the most recent `share` of the battles (by battle id, which starts with its
    date and time) held out whole, so the held-out set is games the network never trained on; share 0: no split."""
    if share <= 0:
        return rows, None
    battle = np.array([json.loads(str(m))["battle"] for m in rows["meta"]])
    ids = sorted(set(battle))
    first = ids[len(ids) - max(1, round(len(ids) * share))]
    held = battle >= first
    return {k: v[~held] for k, v in rows.items()}, {k: v[held] for k, v in rows.items()}


def tune(net: model.Net, rows: dict, a: argparse.Namespace, log=print, heldout: dict | None = None) -> list[dict]:
    """Trains `net` in place; returns one entry per epoch. Without held-out rows: ends at `a.target`, or with the best
    network so far once top-1 has not risen for `a.patience` epochs (or the epochs are used up). With them (the
    owner, 11 Dec 2026, after the 9 Dec network named 82% of its own rows and 37% of the games after them): the best
    network is the one with the lowest log-loss on the held-out rows, and training ends once that has not fallen for
    `a.patience` epochs; `a.target` is not used."""
    before = copy.deepcopy(net).eval()
    for p in before.parameters():
        p.requires_grad_(False)
    for name, p in net.named_parameters():
        p.requires_grad_(name.split(".")[0] in PARTS[a.train] if PARTS[a.train] else True)
    optimizer = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=a.lr)
    rng, history, n = np.random.default_rng(a.seed), [], len(rows["label"])
    best, kept = None, None
    for epoch in range(1, a.max_epochs + 1):
        net.train()
        for obs, seq, label in batches(rows, rng.permutation(n), a.batch):
            out = forward(net, obs, seq, a.device)
            with torch.no_grad():
                was = forward(before, obs, seq, a.device)
            loss = named(out["opp_scores"], torch.as_tensor(label, device=a.device), a.smooth)
            held = (out["value"] - was["value"]).pow(2).mean() + (out["matrix"] - was["matrix"]).pow(2).mean()
            optimizer.zero_grad()
            (loss + a.keep * held).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
        got = {"epoch": epoch, **measure(net, rows, a.device, a.batch), **moved(net, before, rows, a.device, a.batch)}
        if heldout is not None:
            got["held"] = measure(net, heldout, a.device, a.batch)
        history.append(got)
        log(json.dumps(got))
        if heldout is not None:
            if best is None or got["held"]["loss"] < best["held"]["loss"]:
                best, kept = got, copy.deepcopy(net.state_dict())
            if epoch - best["epoch"] >= a.patience:
                break
            continue
        if best is None or got["top1"] > best["top1"]:
            best, kept = got, copy.deepcopy(net.state_dict())
        if got["top1"] >= a.target or epoch - best["epoch"] >= a.patience:
            break
    if kept is not None and best is not history[-1] and not getattr(a, "keep_last", False):  # the best, not the last
        net.load_state_dict(kept)
        history.append({**best, "kept": True})
        log("kept: " + json.dumps(best))
    return history


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=Path, default=None, help="the network to start from; default: the live player's")
    ap.add_argument("--target", type=float, default=0.9, help="stop once top-1 on the rows reaches this")
    ap.add_argument("--patience", type=int, default=15, help="or once top-1 has not risen for this many epochs")
    ap.add_argument("--max-epochs", type=int, default=300)
    ap.add_argument("--lr", type=float, default=3e-3, help="3e-4 is enough for --train head")
    ap.add_argument(
        "--smooth", type=float, default=0.05, help="the target's share spread over their possible actions"
    )
    ap.add_argument("--keep", type=float, default=1.0, help="weight of holding the value and the matrix as they were")
    ap.add_argument("--train", choices=sorted(PARTS), default="query", help="which parameters train (see PARTS)")
    ap.add_argument("--batch", type=int, default=64, help="windows per step")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--gpu-share", type=float, default=0.5, help="the share of the GPU's memory this may take")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=None, help="only the first N battle folders (a trial)")
    ap.add_argument("--name", default=None, help="the checkpoint's name (default: <start>-live-<rows>)")
    ap.add_argument("--holdout", type=float, default=0.0,
                    help="the most recent share of the battles held out; the best network is then the one that names "
                         "them best (lowest log-loss), and --target is not used")  # fmt: skip
    ap.add_argument("--keep-last", action="store_true", help="keep the last epoch's network, not the best one")
    ap.add_argument("--workers", type=int, default=12, help="processes rebuilding stale rows first (1: in this one)")
    a = ap.parse_args(argv)
    if a.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(a.gpu_share)
    start = a.start or Path(live_rows.rv.live_player()[1]["scorer_args"]["checkpoint"])
    if a.workers > 1:
        live_rows.prefill(a.workers, limit=a.limit)
    rows, counts = live_rows.build(limit=a.limit)
    if not rows:
        raise SystemExit(f"no clean rows: {counts}")
    rows, held = split(rows, a.holdout)
    if held is not None:
        counts["held out"] = {"rows": len(held["label"]), "battles": len({json.loads(str(m))["battle"] for m in held["meta"]}),
                              "from": json.loads(str(held["meta"][0]))["battle"]}  # fmt: skip
    print(json.dumps(counts))
    net, ck = ckpt.load(start, a.device)
    first = measure(net, rows, a.device, a.batch)
    if held is not None:
        first["held"] = measure(net, held, a.device, a.batch)
    print("before:", json.dumps(first))
    began = time.time()
    history = tune(net, rows, a, heldout=held)
    last = {k: v for k, v in history[-1].items() if k not in ("epoch", "kept")}
    run = max(h["epoch"] for h in history)
    if held is not None:
        ended = "held-out loss stopped falling" if run < a.max_epochs else "out of epochs"
    else:
        ended = "target" if last["top1"] >= a.target else "stalled" if run < a.max_epochs else "out of epochs"
    name = a.name or f"{start.stem}-live-{len(rows['label']):05d}"
    extra = {**(ck.get("extra") or {}), "live_tuned": {"from": start.name, "rows": len(rows["label"]), "train": a.train,
             "epochs": history[-1]["epoch"], "ended": ended, "before": first, "after": last}}  # fmt: skip
    train.save(MODELS / f"{name}.pt", net.cpu(), None, extra)
    report = {"start": str(start), "wrote": str(MODELS / f"{name}.pt"), "rows": counts, "before": first, "after": last,
              "ended": ended, "epochs_run": run, "seconds": round(time.time() - began, 1), "epochs": history,
              "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}}  # fmt: skip
    out = HERE / "runs" / "live" / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"after ({ended}, epoch {history[-1]['epoch']}):", json.dumps(last), "->", MODELS / f"{name}.pt")
    return 0


if __name__ == "__main__":
    sys.exit(main())

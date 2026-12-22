"""One gradient step on a batch of whole sequences, checkpoints, and the newest network in a folder.

The network itself (model, contract, decide) and the loader are pcsa's own: `pcsa.network.scorer`.
"""

from __future__ import annotations

from dataclasses import asdict, fields, replace
from pathlib import Path

import torch

from pcsa.network.scorer import contract
from pcsa.network.scorer.checkpoint import load  # noqa: F401  (train.load)
from pcsa.network.scorer.contract import INPUTS
from pcsa.network.scorer.model import Config, Net
from trainer import losses


def optimizer_for(net: Net, cfg) -> torch.optim.Optimizer:
    """Adam at `cfg.lr`, with the temperature in a group of its own (`cfg.tau_lr_mult`) or held still (`cfg.learn_tau`)."""
    net.log_tau.requires_grad_(cfg.learn_tau)
    groups: list[dict] = [{"params": [p for name, p in net.named_parameters() if name != "log_tau"]}]
    if cfg.learn_tau:
        groups.append({"params": [net.log_tau], "lr": cfg.lr * cfg.tau_lr_mult})
    return torch.optim.Adam(groups, lr=cfg.lr)


def used(mb: dict) -> torch.Tensor:
    """The rows of a batch the loss reads: the valid ones and those with copied cells. The others are history."""
    return (mb["valid"] > 0) | mb["cf_ok"].flatten(1).any(1)


def step(net: Net, optimizer: torch.optim.Optimizer, mb: dict, seq: torch.Tensor, cfg: losses.LossConfig, max_grad_norm: float = 1.0) -> dict:
    """One gradient step on one batch of whole sequences (data.minibatch). A loss or gradient that is not finite
    is not applied: the step is flagged `skipped`."""
    net.train()
    out = net({k: mb[k] for k in INPUTS}, seq=seq, need=used(mb))
    loss, stats = losses.compute(out, mb, cfg)
    optimizer.zero_grad(set_to_none=True)
    stats["skipped"] = 0.0
    if not torch.isfinite(loss):
        stats["skipped"] = 1.0
        return stats
    loss.backward()
    stats["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm))
    if stats["grad_norm"] != stats["grad_norm"] or stats["grad_norm"] == float("inf"):
        optimizer.zero_grad(set_to_none=True)
        stats["skipped"] = 1.0
        return stats
    optimizer.step()
    stats["tau"] = float(net.temperature().detach())
    return stats


def save(path: Path | str, net: Net, optimizer: torch.optim.Optimizer | None, extra: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": net.state_dict(), "config": asdict(net.cfg), "layout": net.layout.describe(), "cg": contract.cg_contract(),
                "optimizer": None if optimizer is None else optimizer.state_dict(), "extra": extra}, path)  # fmt: skip


def arch(text: str) -> dict:
    """"d=128,heads=8,matchups=1" -> {field of the network's Config: value of its type}."""
    types = {f.name: type(f.default) for f in fields(Config)}
    out: dict = {}
    for part in filter(None, text.split(",")):
        k, _, v = (x.strip() for x in part.partition("="))
        if k not in types:
            raise ValueError(f"{k!r} is not a network setting ({', '.join(types)})")
        t = types[k]
        out[k] = v.lower() in ("1", "true", "yes") if t is bool else tuple(int(x) for x in v.split("/")) if t is tuple else t(v)
    return out


def fresh(like: Path | str, device="cpu", seed: int = 0, changes: dict | None = None) -> tuple[Net, dict]:
    """A new network with random weights, built as the checkpoint `like` is but for `changes` (Config fields); its
    checkpoint dict has no training."""
    old, _ = load(like, "cpu")
    cfg = replace(old.cfg, **(changes or {}))
    if cfg.d % cfg.heads or (cfg.d // cfg.heads) % 2:
        raise ValueError(f"d {cfg.d} must split into {cfg.heads} heads of an even width")
    torch.manual_seed(seed)
    net = Net(old.layout, cfg).to(device)
    return net, {"config": asdict(net.cfg), "layout": old.layout.describe(), "extra": {}}


def rebuilt(net: Net, changes: dict) -> Net:
    """The same weights in a network with these Config changes, which must add or drop none (attention)."""
    out = Net(net.layout, replace(net.cfg, **changes)).to(next(net.parameters()).device)
    out.load_state_dict(net.state_dict())
    return out


def trained(ck: dict) -> int:
    """Iterations of training behind a checkpoint, counted through every run it came from."""
    extra = ck.get("extra") or {}
    return int(extra.get("trained_iterations", extra.get("iteration", 0)))


def latest(folder: Path | str) -> Path | None:
    """The most trained network in `folder` that fits this CG build's layout; None if there is none."""
    want, best = contract.layout().hash, None
    for path in sorted(Path(folder).glob("*.pt")):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(ck, dict) or "model" not in ck or (ck.get("layout") or {}).get("hash") != want:
            continue
        if best is None or trained(ck) >= best[0]:
            best = (trained(ck), path)
    return None if best is None else best[1]

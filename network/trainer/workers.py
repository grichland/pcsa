"""Collectors side by side: each a process of its own that plays a share of an iteration's games (collect.collect)
with its own copies of the networks, loaded from their checkpoint files. The games of one iteration land in
`<iteration dir>/part-<k>/`."""

from __future__ import annotations

import multiprocessing as mp
import traceback
from dataclasses import replace
from pathlib import Path


def _serve(conn, device: str) -> None:
    """A collector process: takes jobs (a CollectConfig, where to write, {player: checkpoint}) until told to stop."""
    from trainer import collect, train

    kept: dict = {}  # checkpoint path -> (its modification time, the network)
    while True:
        job = conn.recv()
        if job is None:
            return
        try:
            nets = {}
            for name, path in job["nets"].items():
                stamp = Path(path).stat().st_mtime_ns
                if kept.get(path, (None, None))[0] != stamp:
                    kept[path] = (stamp, train.load(path, device)[0].eval().requires_grad_(False))
                nets[name] = kept[path][1]
            for path in [p for p in kept if p not in job["nets"].values()]:
                del kept[path]
            info = collect.collect(job["cfg"], job["out"], None, device, log=lambda *_: None, nets=nets)
            _release(device)
            conn.send(("ok", info))
        except Exception:
            conn.send(("error", traceback.format_exc()))


def _release(device) -> None:
    """Graphics memory this process has set aside but does not use goes back, for the processes beside it."""
    import gc

    import torch

    if str(device).startswith("cuda"):
        gc.collect()
        torch.cuda.empty_cache()


def _merge(infos: list[dict]) -> dict:
    """The counts of several collections as one."""
    out = {k: sum(i[k] for i in infos) for k in ("games", "shards", "rows", "sequences", "branched_rows", "pairs")}
    out["mb"] = round(sum(i["mb"] for i in infos), 1)
    out["seconds"] = max(i["seconds"] for i in infos)
    stats: dict = {}
    for i in infos:
        for k, v in i["stats"].items():
            stats[k] = stats.get(k, 0) + v
    out["stats"] = stats
    copies = [i["copies"] for i in infos if "copies" in i]
    if copies:
        out["copies"] = {k: round(sum(c[k] for c in copies), 1) for k in ("roots", "pairs", "played", "void", "seconds")}
        finished: dict = {}
        for c in copies:
            for k, v in c.get("finished", {}).items():
                finished[k] = finished.get(k, 0) + v
        if finished:
            out["copies"]["finished"] = finished
    return out


class Collectors:
    """`n` collector processes, kept for the run. Each has the collection's full number of games in flight: a
    collector's speed depends on it. Between jobs a collector gives back the graphics memory it does not hold."""

    def __init__(self, n: int, device: str) -> None:
        ctx = mp.get_context("spawn")
        self.pipes, self.procs = [], []
        for _ in range(n):
            here, there = ctx.Pipe()
            p = ctx.Process(target=_serve, args=(there, str(device)), daemon=True)
            p.start()
            self.pipes.append(here)
            self.procs.append(p)

    def collect(self, cfg, out_dir: Path | str, nets: dict[str, str]) -> dict:
        """`cfg.games` games among the collectors, each with a seed of its own. `nets`: {player: checkpoint}."""
        n = len(self.pipes)
        for k, pipe in enumerate(self.pipes):
            part = replace(cfg, games=cfg.games // n + (1 if k < cfg.games % n else 0),
                           copy_slots=max(cfg.copy_slots // 2, 64), seed=cfg.seed * 16 + k + 1)  # fmt: skip
            pipe.send({"cfg": part, "out": str(Path(out_dir) / f"part-{k}"), "nets": {a: str(b) for a, b in nets.items()}})
        answers = [pipe.recv() for pipe in self.pipes]
        failed = [text for status, text in answers if status != "ok"]
        if failed:
            raise RuntimeError("a collector failed:\n" + failed[0])
        return _merge([info for _, info in answers])

    def close(self) -> None:
        for pipe in self.pipes:
            try:
                pipe.send(None)
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=20)
            if p.is_alive():
                p.terminate()

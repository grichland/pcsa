"""Collected decisions on disk, and their batches.

A shard is one .npz. Decisions are stored as whole sequences: a seat's decisions of one game, in order, because
the network's memory needs them. Arrays, with R rows, S sequences, C branched rows:

  per row [R, ...]
    rows, row_ids, field, last, last_ids, mask, opp_prior, kind, seat, decision   the observation (MODEL.md 3)
    own_action, opp_action, opp_forced, opp_move, opp_shown                       the labels (MODEL.md 7)
    opp_true_slot, opp_true_moves, opp_true_item, opp_true_ability, opp_true_nature, opp_true_points
    labelled   the row carries labels and a result (False: history only, e.g. the earlier rows of a heuristic sequence)
    actor      who chose own_action: index into meta["players"]
    logp, value_pred   the model's own log-probability and value when it was the actor (PPO), else 0
    fallbacks  CG's opp_sets fallbacks on the row (heuristic fill only)
  per sequence [S]
    seq_len, seq_game (the same number for both seats of a game), seq_seat, seq_outcome (+1 win, -1 loss, 0 tie
    or cut short, for the seat), seq_truncated, seq_turns, seq_fill (0 true builds, 1 heuristic build as it stood
    at the last row), seq_team [S, 2] (pool index of the seat's team, the other's), seq_actor [S, 2] (the seat's
    player, the other's)
  per branched row [C]
    cf_row            its row number in the shard
    cf_result [14, 14]  result for the seat of (our action a, their action b as this row's opp_prior numbers it)
    cf_ok [14, 14]      the pair was legal and its copy was played to the end
    cf_finisher       who played the copies to the end: index into meta["finishers"]
  meta   JSON: players, finishers, the collector's settings, CG's contract
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import torch

from pcsa.network.scorer.contract import ACTIONS, INPUTS

OBS_KEYS = (*INPUTS, "kind", "seat", "decision")
LABEL_KEYS = ("own_action", "opp_action", "opp_forced", "opp_move", "opp_shown")
TRUE_KEYS = ("opp_true_slot", "opp_true_moves", "opp_true_item", "opp_true_ability", "opp_true_nature", "opp_true_points")
ROW_EXTRA = {"labelled": np.bool_, "actor": np.int8, "logp": np.float32, "value_pred": np.float32, "fallbacks": np.int16}
ROW_KEYS = (*OBS_KEYS, *LABEL_KEYS, *TRUE_KEYS, *ROW_EXTRA)
SEQ_KEYS = ("seq_game", "seq_seat", "seq_outcome", "seq_truncated", "seq_turns", "seq_fill", "seq_team", "seq_actor")
SEQ_DTYPES = {"seq_game": np.int64, "seq_seat": np.int8, "seq_outcome": np.float32, "seq_truncated": np.bool_, "seq_turns": np.int32,
              "seq_fill": np.int8, "seq_team": np.int32, "seq_actor": np.int8}  # fmt: skip
LOSS_KEYS = ("kind", "own_action", "opp_action", "opp_forced", "opp_shown", "labelled", "actor", "logp", "value_pred")


def save(path: Path | str, sequences: list[dict], meta: dict) -> dict:
    """`sequences`: each {row key: array [T, ...]} plus its seq_* values and "cf": [(row in the sequence,
    result [14, 14], ok [14, 14], finisher)]. -> counts."""
    data = {k: np.concatenate([s[k] for s in sequences]) for k in ROW_KEYS}
    data["seq_len"] = np.asarray([len(s["kind"]) for s in sequences], np.int32)
    for k in SEQ_KEYS:
        data[k] = np.asarray([s[k] for s in sequences], SEQ_DTYPES[k])
    start = np.concatenate([[0], np.cumsum(data["seq_len"])[:-1]])
    cf = [(int(start[i]) + int(t), r, ok, f) for i, s in enumerate(sequences) for (t, r, ok, f) in s.get("cf", ())]
    data["cf_row"] = np.asarray([c[0] for c in cf], np.int64)
    data["cf_result"] = np.stack([c[1] for c in cf]).astype(np.float32) if cf else np.zeros((0, ACTIONS, ACTIONS), np.float32)
    data["cf_ok"] = np.stack([c[2] for c in cf]).astype(np.bool_) if cf else np.zeros((0, ACTIONS, ACTIONS), np.bool_)
    data["cf_finisher"] = np.asarray([c[3] for c in cf], np.int8)
    data["meta"] = np.asarray(json.dumps(meta))
    tmp = Path(str(path) + ".part.npz")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as zf:  # an .npz, compressed lightly: writing is not the slow part
        for k, v in data.items():
            with zf.open(k + ".npy", "w", force_zip64=True) as fh:
                np.lib.format.write_array(fh, np.asanyarray(v), allow_pickle=False)
    tmp.replace(path)
    return {"rows": int(len(data["kind"])), "sequences": len(sequences), "branched_rows": len(cf),
            "pairs": int(data["cf_ok"].sum()), "mb": round(Path(path).stat().st_size / 1e6, 2)}  # fmt: skip


def meta(path: Path | str) -> dict:
    with np.load(path) as z:
        return json.loads(str(z["meta"]))


def load(paths: list[Path | str], gamma: float = 1.0, keep_truncated: bool = False) -> dict:
    """Shards as one training set: every row key as a tensor [R, ...], `sequences` (row numbers of each, in order),
    `target` (the seat's outcome, times gamma per later decision of the seat), `valid` (the row is trained on),
    `cf_index` [R] (-1, or the row's place in cf_result / cf_ok / cf_finisher), the seq_* arrays, `sequence_of`
    (each kept sequence's place in them) and `players`.
    Games cut short carry no result and are left out unless `keep_truncated`."""
    small = ("seq_len", *SEQ_KEYS, "cf_row", "cf_result", "cf_ok", "cf_finisher", "meta")
    parts = []
    for p in paths:
        with np.load(p) as z:
            parts.append({k: z[k] for k in small})
            parts[-1]["kind"] = z["kind"]
    metas = [json.loads(str(p["meta"])) for p in parts]
    players, finishers = metas[0]["players"], metas[0]["finishers"]
    for m in metas:
        if m["players"] != players or m["finishers"] != finishers:
            raise ValueError("shards with different player or finisher lists cannot be mixed")
    # row arrays are filled shard by shard into their final place: the peak is the set itself, not twice it
    counts = [len(p["kind"]) for p in parts]
    ends = np.cumsum(counts)
    out: dict = {}
    for k in ROW_KEYS:
        full = None
        for path, end, count in zip(paths, ends, counts, strict=True):
            with np.load(path) as z:
                a = z[k]
            if full is None:
                full = np.zeros((int(ends[-1]), *a.shape[1:]), a.dtype)
            full[end - count : end] = a
        out[k] = torch.from_numpy(full)
    n = len(out["kind"])
    seq_len = np.concatenate([p["seq_len"] for p in parts])
    for k in SEQ_KEYS:
        out[k] = np.concatenate([p[k] for p in parts])
    start = np.concatenate([[0], np.cumsum(seq_len)[:-1]])
    target, valid = np.zeros(n, np.float32), np.zeros(n, np.float32)
    labelled = out["labelled"].numpy()
    sequences, sequence_of = [], []
    for i, (s, t) in enumerate(zip(start, seq_len, strict=True)):
        rows = np.arange(s, s + t)
        if out["seq_truncated"][i] and not keep_truncated:
            continue
        sequences.append(rows)
        sequence_of.append(i)  # its place in the seq_* arrays
        target[rows] = out["seq_outcome"][i] * gamma ** np.arange(t - 1, -1, -1)
        valid[rows] = labelled[rows]
    out["sequences"], out["sequence_of"], out["seq_len"] = sequences, sequence_of, seq_len
    out["target"], out["valid"] = torch.from_numpy(target), torch.from_numpy(valid)
    cf_index = np.full(n, -1, np.int64)
    shift, at = np.concatenate([[0], np.cumsum([len(p["kind"]) for p in parts])[:-1]]), 0
    for p, sh in zip(parts, shift, strict=True):
        cf_index[p["cf_row"] + sh] = np.arange(at, at + len(p["cf_row"]))
        at += len(p["cf_row"])
    out["cf_index"] = torch.from_numpy(cf_index)
    for k in ("cf_result", "cf_ok", "cf_finisher"):
        out[k] = torch.from_numpy(np.concatenate([p[k] for p in parts]))
    out["players"], out["finishers"], out["meta"] = players, finishers, metas
    return out


def batches(sequences: list[np.ndarray], minibatch: int, generator: torch.Generator | None = None) -> list[list[np.ndarray]]:
    """Whole sequences per batch, so each decision is trained with the history it was made with. Sequences of
    similar length share a batch (a batch is padded to its longest); batches come in random order."""
    shuffled = torch.randperm(len(sequences), generator=generator).tolist()
    order = sorted(shuffled, key=lambda i: len(sequences[i]))
    out, start = [], 0
    while start < len(order):
        end, rows = start, 0
        while end < len(order) and (rows == 0 or rows + len(sequences[order[end]]) <= minibatch):
            rows += len(sequences[order[end]])
            end += 1
        out.append([sequences[i] for i in order[start:end]])
        start = end
    return [out[i] for i in torch.randperm(len(out), generator=generator).tolist()]


def minibatch(data: dict, picked: list[np.ndarray], device, extra: tuple = ()) -> tuple[dict, torch.Tensor]:
    """The rows of `picked` sequences on `device`, with `seq` [G, T] (-1 = padding), the loss's keys and `extra`."""
    idx = torch.from_numpy(np.concatenate(picked))
    seq = torch.full((len(picked), max(len(g) for g in picked)), -1, dtype=torch.long)
    at = 0
    for j, g in enumerate(picked):
        seq[j, : len(g)] = torch.arange(at, at + len(g))
        at += len(g)
    mb = {k: data[k][idx].to(device) for k in (*INPUTS, *LOSS_KEYS, "target", "valid", *extra)}
    cf = data["cf_index"][idx]
    has = cf >= 0
    mb["cf_ok"] = torch.zeros(len(idx), ACTIONS, ACTIONS, dtype=torch.bool)
    mb["cf_result"] = torch.zeros(len(idx), ACTIONS, ACTIONS)
    if has.any():
        mb["cf_ok"][has], mb["cf_result"][has] = data["cf_ok"][cf[has]], data["cf_result"][cf[has]]
    mb["cf_ok"], mb["cf_result"] = mb["cf_ok"].to(device), mb["cf_result"].to(device)
    return mb, seq.to(device)

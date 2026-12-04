"""Loading a pcsa-modeling checkpoint: `load` and `file_hash` (the first 16 hex digits of the file's SHA-256), copied
from pcsa-modeling's pcsa_modeling/train.py; tests/network/test_scorer_copies.py checks it. A checkpoint made on
another CG layout is refused.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from . import contract
from .model import Config, Net


def load(path: Path | str, device="cpu") -> tuple[Net, dict]:
    """A saved network on this CG build's layout. A checkpoint made on another layout is refused."""
    ck = torch.load(path, map_location=device, weights_only=False)
    lay = contract.layout()
    if ck["layout"]["hash"] != lay.hash:
        raise RuntimeError(f"checkpoint layout {ck['layout']['hash'][:12]} is not this CG build's {lay.hash[:12]}")
    try:
        cfg = Config(**ck["config"])
    except TypeError as e:
        raise RuntimeError(f"{path} is from an earlier network; its settings do not fit this one ({e})") from None
    net = Net(lay, cfg).to(device)
    net.load_state_dict(ck["model"])
    return net, ck


def file_hash(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]

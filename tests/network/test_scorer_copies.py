"""The scorer's network files are pcsa-modeling's: model.py, decide.py and contract.py equal pcsa-modeling's after the
import rewrite and the one sentence added to each docstring; checkpoint.load and file_hash are train.py's, and load
the same network and refuse the same checkpoints.

Runs when pcsa-modeling is checked out next to this repository (or at PCSA_MODELING) and skips otherwise."""

from __future__ import annotations

import importlib
import inspect
import os
import re
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
cg = pytest.importorskip("champions_gym")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

from pcsa.common.paths import repo_root  # noqa: E402
from pcsa.network import scorer  # noqa: E402
from pcsa.network.scorer import checkpoint as ckpt  # noqa: E402

MODELING = Path(os.environ.get("PCSA_MODELING") or repo_root().parent / "pcsa-modeling")
CHECKPOINT = repo_root() / "assets" / "models" / "phase-b-w16-iter-00100.pt"
COPIES = ("model.py", "decide.py", "contract.py")


def copied(text: str, name: str) -> str:
    """pcsa-modeling's file as the scorer keeps it: imports from pcsa.network.scorer, the source named in the
    module docstring."""
    lines = [
        line.replace("pcsa_modeling", "pcsa.network.scorer") if re.match(r"\s*(from|import) pcsa_modeling\b", line) else line
        for line in text.split("\n")
    ]
    note = f"\nCopied from pcsa-modeling's pcsa_modeling/{name}; tests/network/test_scorer_copies.py checks it.\n"
    return "\n".join(lines).replace('\n"""\n', "\n" + note + '"""\n', 1)


@pytest.fixture(scope="module")
def modeling() -> Path:
    if not (MODELING / "pcsa_modeling" / "model.py").is_file():
        pytest.skip(f"no pcsa-modeling checkout at {MODELING}")
    return MODELING / "pcsa_modeling"


@pytest.fixture(scope="module")
def train(modeling: Path):
    """pcsa-modeling's train module."""
    sys.path.insert(0, str(modeling.parent))
    try:
        return importlib.import_module("pcsa_modeling.train")
    finally:
        sys.path.remove(str(modeling.parent))


@pytest.mark.parametrize("name", COPIES)
def test_the_copies_are_pcsa_modelings_files(modeling: Path, name: str):
    ours = (Path(scorer.__file__).parent / name).read_text(encoding="utf-8")
    theirs = (modeling / name).read_text(encoding="utf-8")
    assert ours == copied(theirs, name)


def test_load_and_file_hash_are_train_pys(train):
    for fn in ("load", "file_hash"):
        assert inspect.getsource(getattr(ckpt, fn)) == inspect.getsource(getattr(train, fn))


@pytest.mark.skipif(not CHECKPOINT.is_file(), reason="no committed checkpoint")
def test_load_gives_train_pys_network_and_refuses_the_same_checkpoints(train, tmp_path: Path):
    assert ckpt.file_hash(CHECKPOINT) == train.file_hash(CHECKPOINT)
    ours, ck = ckpt.load(CHECKPOINT)
    theirs, _ = train.load(CHECKPOINT)
    assert ours.cfg.__dict__ == theirs.cfg.__dict__
    a, b = ours.state_dict(), theirs.state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    other = tmp_path / "other-layout.pt"
    torch.save({**ck, "layout": {**ck["layout"], "hash": "0" * 64}}, other)
    for load in (ckpt.load, train.load):
        with pytest.raises(RuntimeError, match="is not this CG build's"):
            load(other)

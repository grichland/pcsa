import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pcsa.network.scorer import contract, model  # noqa: E402
from trainer import collect, data  # noqa: E402


@pytest.fixture(scope="session")
def lay():
    return contract.layout()


@pytest.fixture(scope="session")
def net(lay):
    torch.manual_seed(0)
    return model.Net(lay).eval()


@pytest.fixture(scope="session")
def collected(tmp_path_factory, net):
    """A small run with everything on: tower and the model as players, copies finished by tower and by the model,
    heuristic-build sequences."""
    out = tmp_path_factory.mktemp("collected")
    cfg = collect.CollectConfig(games=96, envs=32, seed=5, threads=2, players=(("tower", 0.7), ("model", 0.3)), branch_per_game=1.0,
                                finishers=(("tower", 0.8), ("model", 0.2)), heuristic_per_seat=1.0, shard_games=48, copy_slots=256)  # fmt: skip
    result = collect.collect(cfg, out, net, "cpu", log=lambda *_: None)
    return {"result": result, "data": data.load(sorted(out.glob("shard-*.npz"))), "dir": out}

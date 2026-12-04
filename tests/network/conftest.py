"""The neural network's tests run only against a Champions Gym that speaks the network's model contract.

pcsa's network (network/layout.py) was built for MODEL contract 0.6. Champions Gym 0.9.0.dev0 (Reg M-D) speaks 0.7,
a new observation and action layout, so no 0.6 checkpoint loads; the network waits for a 0.7 one (docs/reg-md.md).
While the contracts differ, these tests are skipped with that reason instead of failing on the layout.

The scorer's tests (test_scorer*.py) are not skipped: the scorer wraps pcsa-modeling's network, built for 0.7.
"""

from __future__ import annotations

import pytest

from pcsa.network import layout


def _cg_contract() -> str | None:
    try:
        from champions_gym import neural
    except ImportError:
        return None
    return getattr(neural, "MODEL_CONTRACT", None)


def pytest_collection_modifyitems(config, items) -> None:
    contract = _cg_contract()
    if contract is None or contract == layout.CONTRACT:
        return
    skip = pytest.mark.skip(
        reason=f"network built for MODEL contract {layout.CONTRACT}; Champions Gym speaks {contract} (docs/reg-md.md)"
    )
    for item in items:
        if "tests/network/" in item.nodeid.replace("\\", "/") and not _scorer_test(item.nodeid):
            item.add_marker(skip)


def _scorer_test(nodeid: str) -> bool:
    return "tests/network/test_scorer" in nodeid.replace("\\", "/")

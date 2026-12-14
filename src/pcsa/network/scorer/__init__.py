"""pcsa's network as Champions Gym's lookahead scorer: scorer.py, its passes (windows.py), action heads (heads.py)
and deeper calls (deeper.py). model.py, decide.py and contract.py are checked copies of the training code;
checkpoint.py loads checkpoints.
"""

from __future__ import annotations

from .scorer import Scorer

__all__ = ["Scorer"]

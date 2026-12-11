"""pcsa's network (723,727 parameters, a window of 16 decisions) as Champions Gym's lookahead scorer
(scorer.py, its passes in windows.py, its action heads in heads.py, the earlier calls of a
decision searched deeper in deeper.py). model.py, decide.py and contract.py came from pcsa-modeling, now
network/ in this repository; checkpoint.py loads the checkpoints.
"""

from __future__ import annotations

from .scorer import Scorer

__all__ = ["Scorer"]

"""pcsa-modeling's network (723,727 parameters, a window of 16 decisions) as Champions Gym's lookahead scorer
(scorer.py, its passes in windows.py, its action heads in heads.py, the earlier calls of a
decision searched deeper in deeper.py). model.py, decide.py and contract.py are copies of pcsa-modeling's;
checkpoint.py loads its checkpoints.
"""

from __future__ import annotations

from .scorer import Scorer

__all__ = ["Scorer"]

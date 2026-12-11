"""Champions Gym ships a Windows wheel only. Elsewhere the scorer's modules, which import it, are not collected; on
Windows a missing gym still fails them."""

import sys

NEEDS_GYM = ["test_scorer.py", "test_scorer_depth.py", "test_scorer_play.py"]
collect_ignore = [] if sys.platform == "win32" else NEEDS_GYM

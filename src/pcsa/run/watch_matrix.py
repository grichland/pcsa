"""The decision matrix's shape on the `pcsa watch` page, used by watch_search (and through it watch_scorer).

Our 11 rows are 4 moves, the same 4 with Mega and 3 switches; their 9 columns are 4 moves (each with its Mega
variant folded in) and 5 switches.
"""

from __future__ import annotations

from pcsa.run.watch_names import pretty

ROWS, COLS = 11, 9
MEGA_AT, SWITCH_AT = 4, 8
MOVES = 4
MEGA_SUFFIX = " + mega"


def row_label(ident: str, names: dict[str, str] | None = None) -> str:
    if ident.endswith(MEGA_SUFFIX):
        return f"{pretty(ident[: -len(MEGA_SUFFIX)], names)} + Mega"
    return pretty(ident, names)

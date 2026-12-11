"""What the model needs from the CG model contract (contracts/MODEL.md 0.7), read from the installed champions_gym.

The only place with knowledge of where things sit in the arrays; the model takes a Layout and uses no column
number of its own.

Copied from pcsa-modeling's pcsa_modeling/contract.py; tests/network/test_scorer_copies.py checks it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

ROWS, OWN_ROWS = 6, 3  # rows 0-2 ours, 3-5 theirs
OPP_ACTIVE = 3  # their active, or the one that just left the field
ACTIONS = 14  # the shared space of both players; 11-13 are never legal
REAL_ACTIONS = 11  # 0-3 move, 4-7 move with Mega, 8-10 switch to that side's row 0-2
MOVE_SLOTS = 4
SWITCH0 = 8
KIND_TURN, KIND_REPLACE = 1, 2
INPUTS = ("rows", "row_ids", "field", "last", "last_ids", "mask", "opp_prior")
OBS = (*INPUTS, "opp_preview", "opp_preview_seen", "seat", "kind", "decision")


@dataclass(frozen=True)
class Layout:
    rows: int  # floats per Pokemon row
    row_ids: int
    field: int
    last: int
    last_ids: int
    slot_base: int  # move slot s of a row: slot_base + slot_stride * s
    slot_stride: int
    is_active: int  # column of `rows`
    is_mega: int
    item_gone: int
    turn: int  # column of `field`: turn / 30
    id_species: int  # columns of `row_ids`
    id_item: int
    id_ability: int
    id_moves: tuple[int, ...]
    id_last_move: int
    last_moves: tuple[int, ...]  # columns of `last_ids`
    last_species: tuple[int, ...]
    species: int  # vocabulary sizes
    items: int
    abilities: int
    moves: int
    hash: str = ""  # champions_gym.neural.layout_hash()
    contract: str = ""

    def plain_columns(self) -> list[int]:
        """Columns of `rows` outside the move slots."""
        lo, hi = self.slot_base, self.slot_base + self.slot_stride * MOVE_SLOTS
        return [c for c in range(self.rows) if not lo <= c < hi]

    def describe(self) -> dict:
        return asdict(self)


def layout() -> Layout:
    """The layout of the installed CG build, with the sizes this package assumes checked."""
    import champions_gym as cg
    import champions_gym.neural as neural

    f, s, v = cg.FEATURES, cg.SHAPES, cg.VOCAB
    col = lambda fid: int(f[fid].columns()[0])  # noqa: E731
    cols = lambda fid: tuple(int(c) for c in f[fid].columns())  # noqa: E731
    if (s["rows"][0], s["mask"][0], s["opp_prior"][0], cg.N_ACTIONS) != (ROWS, ACTIONS, ACTIONS, ACTIONS):
        raise RuntimeError("champions_gym: rows or action space differ from contract 0.7")
    if (cg.KIND_TURN, cg.KIND_REPLACE) != (KIND_TURN, KIND_REPLACE) or len(cols("F7-13")) != MOVE_SLOTS:
        raise RuntimeError("champions_gym: request kinds or move slots differ from contract 0.7")
    c = neural.contract()
    return Layout(
        rows=s["rows"][1], row_ids=s["row_ids"][1], field=s["field"][0], last=s["last"][0], last_ids=s["last_ids"][0],
        slot_base=int(cg.obs.MOVE_BASE), slot_stride=int(cg.obs.MOVE_STRIDE),
        is_active=col("F3-9"), is_mega=col("F3-11"), item_gone=col("F2-2"), turn=col("G1-1"),
        id_species=col("F1-3"), id_item=col("F2-6"), id_ability=col("F2-7"), id_moves=cols("F7-13"), id_last_move=col("F3-14"),
        last_moves=(col("L2-1.1"), col("L2-1.2")), last_species=(col("L2-2.1"), col("L2-2.2")),
        species=int(v["species"]), items=int(v["items"]), abilities=int(v["abilities"]), moves=int(v["moves"]),
        hash=c["layout_hash"], contract=c["contract"],
    )  # fmt: skip


def cg_contract() -> dict:
    """What this CG build gives a model, as champions_gym.neural checks it, plus the build's version."""
    import champions_gym as cg
    import champions_gym.neural as neural

    return {**neural.contract(), "cg_version": cg.__version__}

"""The training loss: the policy read from the matrix (imitation, or PPO), the opponent's action, the value, the
played cell and row, and the cells of game copies.

One target G (the return of the game outcome) is shared by the value head, the played cell M[a, b] and the played
row score[a], so the three stay in the same units; tau alone sets how sharp the policy is.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from pcsa.network.scorer import decide
from pcsa.network.scorer.contract import ACTIONS, KIND_REPLACE


@dataclass(frozen=True)
class LossConfig:
    clip: float = 0.2
    c_value: float = 0.5
    c_entropy: float = 0.01
    c_opp: float = 1.0
    c_cell: float = 0.5
    c_row: float = 0.25
    c_cf: float = 0.5  # copied turns: the cells of every pair toward its played-out result
    shown_only: bool = False  # True: opponent and cell losses only where the game shows the choice (opp_shown)
    bc: bool = True  # imitation: the policy term is cross-entropy on the stored action; False: PPO
    bc_actors: tuple = ()  # indices of the players whose actions are imitated; empty: all of them
    dual_clip: float = 0.0  # >1: a negative advantage's term is held at dual_clip * advantage; 0 = off
    logp_floor: float = 0.0  # >0: a played action's probability below this passes no gradient


def _mean(x: Tensor, w: Tensor) -> Tensor:
    """Weighted mean over a batch; 0 when no row has weight."""
    w = w.to(x.dtype)
    return (torch.where(w > 0, x, torch.zeros_like(x)) * w).sum() / w.sum().clamp_min(1.0)


def _floored_log(p: Tensor, floor: float) -> Tensor:
    """decide.safe_log, but below `floor` the value carries no gradient (1/p times the cap's Jacobian overflows)."""
    if floor <= 0:
        return decide.safe_log(p)
    return torch.where(p > floor, p.clamp_min(floor).log(), decide.safe_log(p).detach())


def _win_loss(raw: Tensor, target: Tensor) -> Tensor:
    """Cross-entropy of tanh(raw), read as a win probability (tanh(raw) + 1) / 2, against an outcome in -1..1.
    Its gradient in `raw` is tanh(raw) - target: a value that is confidently wrong still learns."""
    return F.binary_cross_entropy_with_logits(2.0 * raw, ((target + 1.0) / 2.0).clamp(0.0, 1.0), reduction="none")


def copied_cells(out: dict, b: dict, plain: bool = False) -> tuple[Tensor, Tensor]:
    """(loss, cells) of the copied turns in `b`: matrix[a, b] against the played-out result of each pair. A turn
    counts once, however many pairs it has. Bounded cells are trained as win probabilities; `plain` gives the
    Huber loss of the cells either way, to compare runs by."""
    w = b["cf_ok"].float()
    if "matrix_raw" in out and not plain:
        err = _win_loss(out["matrix_raw"], b["cf_result"].float()) * w
    else:
        err = F.huber_loss(out["matrix"], b["cf_result"].float(), reduction="none") * w
    cells = w.sum((1, 2))
    per_row = err.sum((1, 2)) / cells.clamp_min(1.0)
    rw = (cells > 0).float()
    return (per_row * rw).sum() / rw.sum().clamp_min(1.0), w.sum()


def compute(out: dict, b: dict, cfg: LossConfig) -> tuple[Tensor, dict]:
    """`b` (data.minibatch): kind, own_action, opp_action, opp_forced, opp_shown, target (G), valid, actor, and
    cf_result / cf_ok; for PPO also logp (the old one), advantage and, optionally, pg_weight (a row's weight in
    the policy term) and value_weight (its weight in the value term). Returns (loss, logged scalars)."""
    kind, action = b["kind"].long(), b["own_action"].long().clamp(0, ACTIONS - 1)
    valid = b["valid"].float()
    stats: dict = {}

    # our action
    p_act = out["pi"].gather(1, action[:, None])[:, 0]
    logp = _floored_log(p_act, cfg.logp_floor)
    legal = logp > decide.NEG_INF  # a stored action the mask no longer allows carries no gradient
    safe_logp = torch.where(legal, logp, torch.zeros_like(logp))
    ent = decide.entropy(out["pi"])
    if cfg.bc:
        teacher = torch.ones_like(valid)
        if cfg.bc_actors:
            teacher = torch.isin(b["actor"].long(), torch.as_tensor(cfg.bc_actors, device=valid.device)).float()
        w_pi = valid * legal * teacher
        l_pi = _mean(-safe_logp, w_pi)
        l_ent = torch.zeros_like(l_pi)
    else:
        w_pi = valid * legal * b["pg_weight"] if "pg_weight" in b else valid * legal
        log_ratio = safe_logp - b["logp"]
        if cfg.dual_clip > 1:
            log_ratio = log_ratio.clamp(max=10.0)
        ratio, adv = log_ratio.exp(), b["advantage"]
        surr = torch.min(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv)
        if cfg.dual_clip > 1:
            surr = torch.where(adv < 0, torch.max(surr, cfg.dual_clip * adv), surr)
        l_pi = -_mean(surr, w_pi)
        l_ent = -_mean(ent, valid)

    # who wins
    bounded = "matrix_raw" in out
    w_value = valid * b["value_weight"] if "value_weight" in b else valid
    value_mse = _mean(F.mse_loss(out["value"], b["target"], reduction="none"), w_value)
    l_value = _mean(_win_loss(out["value_raw"], b["target"]), w_value) if bounded else value_mse

    # the opponent's action. Left out: where they had no action at this step (a replace of ours
    # alone: the stand-in 0) and where they were forced; both leave one live entry and teach nothing.
    opp = b["opp_action"].long()
    opp_ok = (opp >= 0).float() * valid
    opp_idx = opp.clamp(0, ACTIONS - 1)
    opp_logp = out["opp_scores"].gather(1, opp_idx[:, None])[:, 0]
    possible = opp_logp > decide.NEG_INF  # a label the prior calls impossible cannot be learned: counted, skipped
    choice = (b["opp_prior"] > 0).sum(-1) > 1
    alone = (kind == KIND_REPLACE) & (opp == 0)
    shown = b["opp_shown"].float() if cfg.shown_only else torch.ones_like(valid)
    w_opp = opp_ok * shown * possible * choice * (~alone) * (1.0 - b["opp_forced"].float())
    l_opp = _mean(-torch.where(possible, opp_logp, torch.zeros_like(opp_logp)), w_opp)

    # the played cell, and the played row, toward the same return as the value
    n = torch.arange(len(action), device=action.device)
    cell = out["matrix"][n, action, opp_idx]
    w_cell = opp_ok * shown
    cell_huber = _mean(F.huber_loss(cell, b["target"], reduction="none"), w_cell)
    row = out["score"].gather(1, action[:, None])[:, 0]
    if bounded:  # the row is a mix of bounded cells: a win probability already
        win = ((b["target"] + 1.0) / 2.0).clamp(0.0, 1.0)
        l_cell = _mean(_win_loss(out["matrix_raw"][n, action, opp_idx], b["target"]), w_cell)
        l_row = _mean(F.binary_cross_entropy(((row + 1.0) / 2.0).clamp(1e-6, 1.0 - 1e-6), win, reduction="none"), valid)
    else:
        l_cell = cell_huber
        l_row = _mean(F.huber_loss(row, b["target"], reduction="none"), valid)

    l_cf, n_cf = copied_cells(out, b)
    loss = (
        l_pi + cfg.c_entropy * l_ent + cfg.c_value * l_value + cfg.c_opp * l_opp
        + cfg.c_cell * l_cell + cfg.c_row * l_row + cfg.c_cf * l_cf
    )  # fmt: skip

    with torch.no_grad():
        pi = out["pi"]
        w_choice = w_pi * (out["legal"].sum(-1) > 1)  # decisions where there was something to choose
        q_pi = torch.where(pi > 0, pi * out["score"], torch.zeros_like(pi)).sum(-1)
        stats.update(
            loss=loss.detach(), pi=l_pi, entropy=_mean(ent, valid), value=l_value, opp=l_opp, cell=l_cell, row=l_row, cf=l_cf,
            # the same three measured one way whatever the loss is, to compare runs by
            value_mse=value_mse, cell_huber=cell_huber, cf_huber=copied_cells(out, b, plain=True)[0],
            match=_mean((pi.argmax(-1) == action).float(), w_choice), n_choice=w_choice.sum(),
            opp_top1=_mean((out["opp_scores"].argmax(-1) == opp).float(), w_opp),
            value_sign=_mean((out["value"].sign() == b["target"].sign()).float(), valid * (b["target"] != 0)),
            # how far the policy-weighted row scores are from the value head: the two readings of the state's worth
            consistency_gap=_mean((q_pi - out["value"]).abs(), valid),
            n_valid=valid.sum(), n_pi=w_pi.sum(), n_opp=w_opp.sum(), n_cell=w_cell.sum(), n_cf=n_cf,
            opp_label_impossible=(opp_ok * (~possible)).sum(), own_label_illegal=(valid * (~legal)).sum(),
            prior_all_zero=(out["prior_all_zero"].float() * valid).sum(),
        )  # fmt: skip
        if not cfg.bc:
            stats.update(approx_kl=_mean(b["logp"] - safe_logp, w_pi), clip_frac=_mean(((ratio - 1).abs() > cfg.clip).float(), w_pi))
    return loss, {k: float(v.detach()) for k, v in stats.items()}

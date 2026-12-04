"""The network's two action heads on tokens the scorer's passes made (windows.py): the opponent's odds and our own.

Net.forward computes both from every decision's tokens after the transformer; the scorer has those tokens for the
positions it reads only, so the same steps are taken here on them (model.py is a copy kept equal to pcsa-modeling's
and is not changed). tests/network/test_scorer_depth.py holds them equal to Net.forward.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from . import decide, model
from .contract import ACTIONS, OPP_ACTIVE, OWN_ROWS, REAL_ACTIONS, ROWS


def _vectors(net: model.Net, out: Tensor, moves: Tensor, rows: Tensor | None) -> tuple[Tensor | None, Tensor]:
    """(our action vectors [B, 11, act] when `rows` is given, theirs [B, 11, act]) from the tokens after the final
    norm [B, 8, d] and the move slots [B, 6, 4, d]. Our active: whichever of rows 0-2 is marked (row 0 when none)."""
    pokemon = out[:, 1 : 1 + ROWS]
    u_opp = net._action_vectors(pokemon[:, OPP_ACTIVE], moves[:, OPP_ACTIVE], pokemon[:, OWN_ROWS:], net.opp_move,
                                net.opp_switch)  # fmt: skip
    if rows is None:
        return None, u_opp
    active = rows[:, :OWN_ROWS, net.layout.is_active].argmax(-1)
    at = torch.arange(len(out), device=out.device)
    u_own = net._action_vectors(pokemon[at, active], moves[at, active], pokemon[:, :OWN_ROWS], net.own_move,
                                net.own_switch)  # fmt: skip
    return u_own, u_opp


def _opp_logits(net: model.Net, state: Tensor, u_opp: Tensor) -> Tensor:
    scale = net.cfg.act**-0.5
    return F.pad((net.opp_query(state)[:, None] * u_opp).sum(-1) * scale, (0, ACTIONS - REAL_ACTIONS))


def opp_odds(net: model.Net, out: Tensor, moves: Tensor, prior: Tensor) -> Tensor:
    """The odds of their 14 actions, not capped (0 where the prior is 0; uniform when the prior is all 0)."""
    _, u_opp = _vectors(net, out, moves, None)
    _, logp, _ = decide.opp_distribution(_opp_logits(net, out[:, model.FIELD], u_opp), prior, net.cfg.max_prob)
    return logp.exp()


def both_odds(net: model.Net, out: Tensor, moves: Tensor, rows: Tensor, mask: Tensor,
              prior: Tensor) -> tuple[Tensor, Tensor]:  # fmt: skip
    """(their odds as `opp_odds`, our policy `pi` [B, 14] as Net.forward gives it: the matrix's rows weighted by
    their capped odds, over the temperature, capped; 0 off the mask, and everywhere where nothing is legal: a kind 3
    leaf)."""
    u_own, u_opp = _vectors(net, out, moves, rows.float())
    assert u_own is not None
    state = out[:, model.FIELD]
    p_opp, logp, _ = decide.opp_distribution(_opp_logits(net, state, u_opp), prior, net.cfg.max_prob)
    scale, pad = net.cfg.act**-0.5, ACTIONS - REAL_ACTIONS
    raw = (net.base(state)[:, :, None] + net.a_bias(u_own) + net.b_bias(u_opp).transpose(1, 2)
           + (net.pair(u_own) @ u_opp.transpose(1, 2)) * scale)  # fmt: skip
    raw = F.pad(raw, (0, pad, 0, pad))
    matrix = torch.tanh(raw) if net.cfg.bounded else raw
    score = decide.expected_score(matrix, p_opp)
    pi, _, no_legal = decide.policy(score, mask, net.temperature(), net.cfg.max_prob)
    return logp.exp(), torch.where(no_legal[:, None], torch.zeros_like(pi), pi)

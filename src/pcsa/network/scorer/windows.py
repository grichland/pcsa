"""The scorer's causal passes: every root and leaf is read as the newest decision of its own window, a fresh causal
pass over the last `window` decisions of our seat ending at it, as the network was trained (Net._transformer).

A world's sequence is its last `window - 1` earlier requests, then its root; a root's window is that sequence. A leaf
whose line holds between positions b1..bn (our replace requests inside the line, oldest first) reads the last
`window` decisions of: its world's sequence, b1..bn, the leaf. Its window therefore starts `start` = max(0, length
of the sequence + n + 1 - window) decisions into the sequence, and the pair (world, start) is the leaf's context:
  - every context is passed once, all in one pass (each right-aligned, the padding in front masked out), and every
    block's keys and values kept; a world's context at start 0 is its root's own window;
  - each between position is stepped once per context a leaf reads it in, over the context and the between
    positions before it (as Block.step steps a decision), its keys and values kept;
  - each leaf is stepped over its context and its between positions.
Rotary positions are relative, so each leaf's answer equals the fresh pass over its window.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from . import model


@dataclass
class Store:
    """Keys and values per block: the contexts' [C, h, M, c] (`ok` [C, M] marks the real ones; each context fills the
    last of `length` decisions) and the between positions' stepped in a context [I, h, S, c]."""

    keys: list[Tensor]
    values: list[Tensor]
    ok: Tensor
    length: int
    between_keys: list[Tensor]
    between_values: list[Tensor]


@dataclass
class Plan:
    """Where every leaf reads: its context, and the between instances (a between position in one context) of its
    window, oldest first. Instances are numbered in the order first needed; each lists the instances before it."""

    contexts: dict[tuple[int, int], int]  # (world, start) -> context, numbered in insertion order
    leaf_context: list[int]
    leaf_chain: list[list[int]]
    row: list[int]  # per instance: its between position's row
    context: list[int]  # per instance
    before: list[list[int]]  # per instance: the instances before it in its line


def plan(lengths: list[int], world: list[int], chains: list[list[int]], window: int) -> Plan:
    """The contexts and between instances for leaves of these worlds (`lengths`: decisions in each world's sequence)
    with these chains of between rows."""
    p = Plan({(w, 0): w for w in range(len(lengths))}, [], [], [], [], [])  # a world's root context first
    instances: dict[tuple[int, int], int] = {}
    for w, chain in zip(world, chains, strict=True):
        if len(chain) > window - 2:
            raise ValueError(f"scorer batch: a line with {len(chain)} between positions; the window holds {window}")
        c = p.contexts.setdefault((w, max(0, lengths[w] + len(chain) + 1 - window)), len(p.contexts))
        ids: list[int] = []
        for row in chain:
            i = instances.get((row, c))
            if i is None:
                i = instances[(row, c)] = len(p.row)
                p.row.append(row)
                p.context.append(c)
                p.before.append(list(ids))
            ids.append(i)
        p.leaf_context.append(c)
        p.leaf_chain.append(ids)
    return p


class Windows:
    """The passes for one network (`net`, in eval mode)."""

    def __init__(self, net: model.Net) -> None:
        self.net = net
        self.blocks = [cast(model.Block, block) for block in net.blocks]
        self.window = int(net.cfg.window)

    def run(self, seqs: list[Tensor], leaves: Tensor, world: list[int], chains: list[list[int]], x: Tensor,
            chunk: int) -> tuple[Tensor, Tensor]:  # fmt: skip
        """seqs: each world's sequence [L_w, S, d] (L_w <= window); leaves: the leaves' tokens [B, S, d], of these
        worlds, with these chains of between rows into x [N, S, d] (every position's tokens). -> (the roots' tokens
        after the final norm [W, S, d], the leaves' tokens after it [B, S, d]). From SCORER.md 0.4 a "world" here is
        any sequence whose last decision is a leaf's ancestor: the parent of a deeper call's leaves (deeper.py)."""
        p = plan([len(s) for s in seqs], world, chains, self.window)
        root_out, store = self._contexts(seqs, p.contexts)
        self._betweens(p, x, store, chunk)
        out = x.new_empty(leaves.shape)
        order = sorted(range(len(leaves)), key=lambda i: (len(p.leaf_chain[i]), p.leaf_context[i]))  # fewer pads
        for at in range(0, len(order), chunk):
            part = order[at : at + chunk]
            ctx = self._ints([p.leaf_context[i] for i in part], leaves.device)
            before = self._padded([p.leaf_chain[i] for i in part], leaves)
            rows = self._ints(part, leaves.device)
            out[rows] = cast(Tensor, self._step(leaves[rows], ctx, before, store)[0])
        return root_out, out

    def _contexts(self, seqs: list[Tensor], contexts: dict[tuple[int, int], int]) -> tuple[Tensor, Store]:
        """One pass over every context, each right-aligned in the longest (the padding in front masked out): the
        worlds' sequences first, whose last decision is the root (read), then the contexts starting later."""
        s, d = seqs[0].shape[1:]
        parts = [seqs[w][start:] for w, start in contexts]  # in context order
        longest = max(len(part) for part in parts)
        padded = seqs[0].new_zeros(len(parts), longest, s, d)
        valid = torch.zeros(len(parts), longest, dtype=torch.bool, device=padded.device)
        for i, part in enumerate(parts):
            padded[i, longest - len(part) :] = part
            valid[i, longest - len(part) :] = True
        out, keys, values = self._pass(padded, valid)
        return out[: len(seqs)], Store(keys, values, valid.repeat_interleave(s, dim=1), longest, [], [])

    def _betweens(self, p: Plan, x: Tensor, store: Store, chunk: int) -> None:
        """Steps every between instance, the oldest of a line first, and keeps its keys and values in `store`."""
        s, d = x.shape[1:]
        shape = (len(p.row), self.blocks[0].heads, s, d // self.blocks[0].heads)
        store.between_keys = [x.new_zeros(shape) for _ in self.blocks]
        store.between_values = [x.new_zeros(shape) for _ in self.blocks]
        depth = np.asarray([len(b) for b in p.before], np.int64)
        for n in sorted(set(depth.tolist())):
            items = np.flatnonzero(depth == n)
            for at in range(0, len(items), chunk):
                part = items[at : at + chunk].tolist()
                rows = self._ints([p.row[i] for i in part], x.device)
                ctx = self._ints([p.context[i] for i in part], x.device)
                _, keys, values = self._step(x[rows], ctx, self._padded([p.before[i] for i in part], x), store, False)
                for layer, (k, v) in enumerate(zip(keys, values, strict=True)):
                    store.between_keys[layer][part] = k
                    store.between_values[layer][part] = v

    def _step(self, x: Tensor, ctx: Tensor, before: Tensor, store: Store,
              read: bool = True) -> tuple[Tensor | None, list[Tensor], list[Tensor]]:  # fmt: skip
        """x [B, S, d], each the newest decision after its context `ctx` [B] and the between instances `before`
        [B, m] (-1 pads), as Block.step passes it. -> (its tokens after the final norm [B, S, d] when `read`, and
        its keys and values in every block [B, h, S, c]; without `read` the last block's attention is skipped)."""
        b, s, _ = x.shape
        real = before >= 0
        pos = (store.length + real.sum(1))[:, None].expand(b, s)
        own = torch.ones(b, s, dtype=torch.bool, device=x.device)
        allowed = torch.cat([own, store.ok[ctx], real.repeat_interleave(s, dim=1)], dim=1)[:, None, None, :]
        at = before.clamp_min(0)
        h, out_keys, out_values = x, [], []
        for layer, block in enumerate(self.blocks):
            q, k, v = block._qkv(h, pos)
            if read or layer < len(self.blocks) - 1:
                keys, values = [k, store.keys[layer][ctx]], [v, store.values[layer][ctx]]
                if before.shape[1]:
                    keys.append(store.between_keys[layer][at].transpose(1, 2).flatten(2, 3))
                    values.append(store.between_values[layer][at].transpose(1, 2).flatten(2, 3))
                kv = torch.cat(keys, dim=2), torch.cat(values, dim=2)
                h = block._finish(h, F.scaled_dot_product_attention(q, *kv, attn_mask=allowed))
            out_keys.append(k)
            out_values.append(v)
        return (self.net.final(h) if read else None), out_keys, out_values

    def _pass(self, seq: Tensor, valid: Tensor) -> tuple[Tensor, list[Tensor], list[Tensor]]:
        """A fresh causal pass over seq [G, L, S, d] (oldest first; valid [G, L]: padding is seen by no other
        decision), as Net._windows makes it. -> (the last decision's tokens after the final norm [G, S, d], and every
        block's keys and values [G, h, L * S, c], as Block.forward computes them)."""
        g, length, s, d = seq.shape
        dec = torch.arange(length, device=seq.device).repeat_interleave(s)
        back = dec[:, None] - dec[None, :]
        allowed = ((back >= 0) & (valid.repeat_interleave(s, dim=1)[:, None, :] | (back == 0)))[:, None]
        h = seq.flatten(1, 2)
        keys, values = [], []
        for i, block in enumerate(self.blocks):
            q, k, v = block._qkv(h, dec[None])
            keys.append(k)
            values.append(v)
            if i == len(self.blocks) - 1:
                q, allowed, h = q[:, :, -s:], allowed[:, :, -s:], h[:, -s:]
            h = block._finish(h, F.scaled_dot_product_attention(q, k, v, attn_mask=allowed))
        return self.net.final(h), keys, values

    @staticmethod
    def _ints(values: list[int], device: torch.device) -> Tensor:
        return torch.as_tensor(values, dtype=torch.long, device=device)

    @staticmethod
    def _padded(lists: list[list[int]], like: Tensor) -> Tensor:
        """Lists of instance numbers as [B, longest], -1 padding."""
        width = max((len(a) for a in lists), default=0)
        return torch.as_tensor([a + [-1] * (width - len(a)) for a in lists], dtype=torch.long,
                               device=like.device).reshape(len(lists), width)  # fmt: skip

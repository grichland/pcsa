"""The stage 2 network on the CG 0.7 layout: token encoders, a causal transformer, and the decision-matrix outputs.

Tokens (8 per decision, each `d` wide): field, six Pokemon (ours 0-2, theirs 3-5), last turn; with `matchups`, then
one per pair (ours i, theirs j), 17 in all.
Causal transformer, by `attention`:
  rolling   a decision is passed as the last of a rolling window of up to `window` decisions; its tokens attend to
            each other and to every token of the earlier decisions in that window, which are computed afresh in
            every window. A game of 18 decisions at window 16 is three entries: 1-16, 2-17, 3-18. Step-by-step play
            gives the same result from a Cache: the newest decision alone over kept keys and values while the
            window still starts at the game's first decision, the whole window from kept tokens after that.
  sliding   each decision's tokens are computed once per block: in every block a token attends to the tokens of
            its own decision and of the `window - 1` before it, in that block (banded causal attention over the
            game). Step-by-step play keeps each block's keys and values of the last `window - 1` decisions.
Outputs, all reading the field token as the state:
  opp_scores [14]   the opponent's action (log-probabilities, live only where opp_prior is)
  matrix [14, 14]   the value of every pair (our action, their action), in game-outcome units
  scores [14]       our action: the matrix's rows weighted by the opponent's predicted action, over the temperature
  value             who wins, one number

Copied from pcsa-modeling's pcsa_modeling/model.py; tests/network/test_scorer_copies.py checks it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from pcsa.network.scorer import decide
from pcsa.network.scorer.contract import ACTIONS, INPUTS, MOVE_SLOTS, OPP_ACTIVE, OWN_ROWS, REAL_ACTIONS, ROWS, Layout

TOKENS = ROWS + 2  # without matchups; a network's own count is Net.tokens
MATCHUPS = OWN_ROWS * (ROWS - OWN_ROWS)
FIELD, LAST = 0, TOKENS - 1
LOG_TAU_MIN, LOG_TAU_MAX = -7.0, 1.0  # temperature between about 0.001 and 2.7
ATTENTION = ("rolling", "sliding")
BAND_CHUNK = 8  # sliding, whole games: query decisions per attention block, each also seeing the window - 1 before


@dataclass(frozen=True)
class Config:
    d: int = 64  # width of a token
    layers: int = 4
    heads: int = 4
    ffn_mult: float = 2.0  # gated feed-forward width / d
    window: int = 16  # decisions a token can see, its own included
    enc_hidden: tuple = (256, 128)  # hidden widths of every token encoder
    head_hidden: int = 128  # hidden width of the networks after the transformer
    act: int = 32  # width of an action vector
    emb_species: int = 32
    emb_item: int = 16
    emb_ability: int = 16
    emb_move: int = 32
    detach_opp: bool = True  # the policy gradient does not flow into the opponent head
    max_prob: float = 0.9  # no action of either side is given more than this while another is possible
    tau: float = 0.05  # starting temperature: the matrix is in game-outcome units (-1..1)
    bounded: bool = False  # the cells and the value pass through tanh, and are trained as win probabilities
    matchups: bool = False  # a token per (our Pokemon, their Pokemon) pair after the eight
    attention: str = "rolling"  # rolling or sliding (module docstring)


def chain(*widths: int) -> nn.Sequential:
    """Linear layers through these widths, with a GELU between every pair of them."""
    layers: list[nn.Module] = []
    for i, (a, b) in enumerate(zip(widths, widths[1:], strict=False)):
        if i:
            layers.append(nn.GELU())
        layers.append(nn.Linear(a, b))
    return nn.Sequential(*layers)


def rotate(x: Tensor, pos: Tensor) -> Tensor:
    """Rotary position embedding: x [..., c] (c even) turned by its position; `pos` broadcasts to x's leading shape."""
    half = x.shape[-1] // 2
    freq = 10000.0 ** (-torch.arange(half, device=x.device, dtype=x.dtype) / half)
    angle = pos.to(x.dtype)[..., None] * freq
    cos, sin = angle.cos(), angle.sin()
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)


class Block(nn.Module):
    """Pre-norm block: attention, then a gated feed-forward. Position is rotary, by decision number: the tokens of
    one decision share a position, so only how many decisions back a token is matters."""

    def __init__(self, d: int, heads: int, hidden: int) -> None:
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.gate_up, self.down = nn.Linear(d, 2 * hidden), nn.Linear(hidden, d)

    def _qkv(self, x: Tensor, pos: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """x [N, L, d], decision number pos [N or 1, L] -> queries and keys (both turned), values: [N, h, L, c]."""
        n, length, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(n, length, 3, self.heads, d // self.heads).unbind(2)
        turn = pos[..., None]
        return rotate(q, turn).transpose(1, 2), rotate(k, turn).transpose(1, 2), v.transpose(1, 2)

    def _finish(self, x: Tensor, a: Tensor) -> Tensor:
        x = x + self.proj(a.transpose(1, 2).flatten(2))
        gate, up = self.gate_up(self.ln2(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up)

    def forward(self, x: Tensor, pos: Tensor, allowed: Tensor, tail: int = 0) -> Tensor:
        """Entries at once. x [E, L, d]: every token of an entry in order; allowed [E, 1, L, L]: who may look at
        whom. With `tail`, only the last `tail` tokens of each entry are computed (they still attend to all)."""
        q, k, v = self._qkv(x, pos)
        if tail:
            q, allowed, x = q[:, :, -tail:], allowed[:, :, -tail:], x[:, -tail:]
        return self._finish(x, F.scaled_dot_product_attention(q, k, v, attn_mask=allowed))

    def step(self, x: Tensor, pos: Tensor, keys: Tensor, values: Tensor, ok: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """The newest decision alone. x [B, S, d], decision number pos [B]; keys, values [B, h, M, c] of earlier
        decisions' tokens and ok [B, M]. -> (out, this decision's keys, its values: [B, h, S, c])."""
        b, s, _ = x.shape
        q, k, v = self._qkv(x, pos[:, None].expand(b, s))
        allowed = torch.cat([torch.ones(b, s, dtype=torch.bool, device=x.device), ok], dim=1)[:, None, None, :]
        a = F.scaled_dot_product_attention(q, torch.cat([k, keys], dim=2), torch.cat([v, values], dim=2), attn_mask=allowed)
        return self._finish(x, a), k, v


class Cache:
    """What step-by-step play keeps per slot (one seat of one game): the encoded tokens of its last `window - 1`
    decisions, before the transformer, and, for the game's first `window - 1` decisions, their keys and values
    in every block. While the window still starts at the game's first decision those keys and values are what a
    fresh pass would compute, so only the newest decision is passed; after that the whole window is.
    Size: slots x (window - 1) x S x d x (1 + 2 x layers) floats (0.28 MB per slot at the defaults).
    With sliding attention no tokens are kept: the keys and values of the last `window - 1` decisions are a ring
    (decision i at i % size), the newest decision alone is passed over them."""

    def __init__(self, net: Net, slots: int, device=None) -> None:
        cfg = net.cfg
        self.size = max(cfg.window - 1, 1)
        self.sliding = cfg.attention == "sliding"
        kept = 0 if self.sliding else self.size
        self.tokens = torch.zeros(slots, kept, net.tokens, cfg.d, device=device)  # a ring, newest at count - 1
        shape = (slots, max(cfg.layers, 1), cfg.heads, self.size, net.tokens, cfg.d // cfg.heads)
        self.keys, self.values = torch.zeros(shape, device=device), torch.zeros(shape, device=device)  # by decision
        self.count = torch.zeros(slots, dtype=torch.long, device=device)  # decisions passed so far

    @property
    def slots(self) -> int:
        return self.count.shape[0]

    def reset(self, slots) -> None:
        """A new game for these slots."""
        self.count[torch.as_tensor(slots, dtype=torch.long, device=self.count.device)] = 0

    def grow(self, need: int) -> None:
        """At least `need` slots, the old ones kept."""
        have = self.slots
        if need <= have:
            return
        n = max(need, 2 * have)
        for name in ("tokens", "keys", "values", "count"):
            old = getattr(self, name)
            new = torch.zeros(n, *old.shape[1:], dtype=old.dtype, device=old.device)
            new[:have] = old
            setattr(self, name, new)

    def copy_from(self, other: Cache, src, dst) -> None:
        """Slots `dst` here become copies of slots `src` of `other`."""
        src = torch.as_tensor(src, dtype=torch.long, device=other.count.device)
        dst = torch.as_tensor(dst, dtype=torch.long, device=self.count.device)
        self.tokens[dst], self.count[dst] = other.tokens[src], other.count[src]
        self.keys[dst], self.values[dst] = other.keys[src], other.values[src]

    def push(self, slots: Tensor, x: Tensor) -> None:
        """One more decision of these slots: its encoded tokens x [B, S, d]."""
        count = self.count[slots]
        if not self.sliding:
            self.tokens[slots, count % self.size] = x
        self.count[slots] = count + 1


class Net(nn.Module):
    def __init__(self, layout: Layout, cfg: Config | None = None) -> None:
        super().__init__()
        self.cfg = cfg = cfg or Config()
        if cfg.attention not in ATTENTION:
            raise ValueError(f"attention {cfg.attention!r}: one of {', '.join(ATTENTION)}")
        self.layout = lay = layout
        d, hid, hh, act = cfg.d, tuple(cfg.enc_hidden), cfg.head_hidden, cfg.act
        self.species = nn.Embedding(lay.species, cfg.emb_species, padding_idx=0)
        self.item = nn.Embedding(lay.items, cfg.emb_item, padding_idx=0)
        self.ability = nn.Embedding(lay.abilities, cfg.emb_ability, padding_idx=0)
        self.move = nn.Embedding(lay.moves, cfg.emb_move, padding_idx=0)
        self.register_buffer("plain_cols", torch.tensor(lay.plain_columns()), persistent=False)

        # token encoders
        self.slot_net = chain(lay.slot_stride + cfg.emb_move, *hid, d)
        self.slot_pos = nn.Parameter(torch.randn(MOVE_SLOTS, d) * 0.02)
        self.empty_slot = nn.Parameter(torch.randn(d) * 0.02)  # move id 0: no move in the slot
        emb = cfg.emb_species + cfg.emb_item + cfg.emb_ability + cfg.emb_move  # the last: the move it used last
        self.pokemon_net = chain(len(self.plain_cols) + emb, *hid, d)
        self.moves_to_pokemon = nn.Linear(d, d)
        self.field_net = chain(lay.field, *hid, d)
        self.last_net = chain(lay.last + 2 * cfg.emb_move + 2 * cfg.emb_species, *hid, d)
        self.token_type = nn.Parameter(torch.randn(TOKENS, d) * 0.02)

        hidden = max(8, round(cfg.ffn_mult * d / 8) * 8)
        self.blocks = nn.ModuleList([Block(d, cfg.heads, hidden) for _ in range(cfg.layers)])
        self.final = nn.LayerNorm(d)

        # action vectors: one per own action and one per opponent action, each pointing at input tokens
        self.own_move, self.opp_move = chain(2 * d + 1, hh, hh, d, act), chain(2 * d + 1, hh, hh, d, act)  # +1: Mega
        self.own_switch, self.opp_switch = chain(d, hh, hh, d, act), chain(d, hh, hh, d, act)
        self.opp_query = chain(d, d, act)
        self.pair = nn.Linear(act, act, bias=False)  # ours against theirs
        self.a_bias, self.b_bias = chain(act, act, 1), chain(act, act, 1)
        self.base = chain(d, hh, d, REAL_ACTIONS)  # one baseline per own action from the state
        self.log_tau = nn.Parameter(torch.tensor(float(cfg.tau)).log())
        self.value = chain(d, hh, d, 1)
        self.tokens = TOKENS + (MATCHUPS if cfg.matchups else 0)
        if cfg.matchups:  # made last: a network without them is built as before
            self.matchup_net = chain(2 * d, d, d)
            self.matchup_type = nn.Parameter(torch.randn(d) * 0.02)
            self.matchup_own = nn.Parameter(torch.randn(OWN_ROWS, d) * 0.02)
            self.matchup_opp = nn.Parameter(torch.randn(ROWS - OWN_ROWS, d) * 0.02)

    # Encoders ----------------------------------------------------------------------------------------------------
    def embed(self, b: dict) -> tuple[Tensor, Tensor]:
        """-> (tokens [N, S, d] before the transformer, S = self.tokens; move-slot vectors [N, 6, 4, d])."""
        lay = self.layout
        rows, ids = b["rows"].float(), b["row_ids"].long()
        n = rows.shape[0]
        lo, hi = lay.slot_base, lay.slot_base + lay.slot_stride * MOVE_SLOTS
        move_ids = ids[..., list(lay.id_moves)]
        slots = rows[..., lo:hi].reshape(n, ROWS, MOVE_SLOTS, lay.slot_stride)
        moves = self.slot_net(torch.cat([slots, self.move(move_ids)], dim=-1)) + self.slot_pos
        moves = moves + (move_ids == 0)[..., None] * self.empty_slot
        emb = torch.cat(
            [
                self.species(ids[..., lay.id_species]),
                self.item(ids[..., lay.id_item]),
                self.ability(ids[..., lay.id_ability]),
                self.move(ids[..., lay.id_last_move]),
            ],
            dim=-1,
        )
        pokemon = self.pokemon_net(torch.cat([rows[..., self.plain_cols], emb], dim=-1))
        pokemon = pokemon + self.moves_to_pokemon(moves.mean(-2))
        li = b["last_ids"].long()
        last_emb = [self.move(li[:, i]) for i in lay.last_moves] + [self.species(li[:, i]) for i in lay.last_species]
        last = self.last_net(torch.cat([b["last"].float(), *last_emb], dim=-1))
        x = torch.cat([self.field_net(b["field"].float())[:, None], pokemon, last[:, None]], dim=1) + self.token_type
        if self.cfg.matchups:
            x = torch.cat([x, self._matchups(x[:, 1 : 1 + ROWS])], dim=1)
        return x, moves

    def _matchups(self, pokemon: Tensor) -> Tensor:
        """[N, 6, d] Pokemon tokens -> [N, 9, d]: (ours i, theirs j), i-major."""
        own, opp = pokemon[:, :OWN_ROWS], pokemon[:, OWN_ROWS:]
        n, a, b, d = own.shape[0], own.shape[1], opp.shape[1], own.shape[2]
        pair = torch.cat([own[:, :, None].expand(n, a, b, d), opp[:, None].expand(n, a, b, d)], dim=-1)
        m = self.matchup_net(pair) + self.matchup_type + self.matchup_own[:, None] + self.matchup_opp[None]
        return m.reshape(n, a * b, d)

    # Causal transformer ------------------------------------------------------------------------------------------
    def _windows(self, h: Tensor, valid: Tensor, last_only: bool = False) -> Tensor:
        """Entries at once. h [E, L, S, d]: L <= window decisions of S tokens, oldest first; valid [E, L].
        A token sees its own decision and the earlier ones of its entry. -> [E, L, S, d]; with `last_only` the
        last block computes the last decision alone and the result is its tokens [E, S, d]."""
        e, length, s, d = h.shape
        dec = torch.arange(length, device=h.device).repeat_interleave(s)  # the decision of each token
        back = dec[:, None] - dec[None, :]
        seen = valid.repeat_interleave(s, dim=1)[:, None, :] | (back == 0)  # padding looks at itself: no empty row
        allowed = ((back >= 0) & seen)[:, None]
        h = (h * valid[..., None, None]).flatten(1, 2)
        for i, block in enumerate(self.blocks):
            h = block(h, dec[None], allowed, s if last_only and i == len(self.blocks) - 1 else 0)
        h = self.final(h)
        return h[:, -s:] if last_only else h.view(e, length, s, d)

    def _band(self, h: Tensor) -> Tensor:
        """Sliding attention over whole games. h [G, T, S, d], oldest first; padding only after a game's last
        decision (no earlier decision sees it). -> [G, T, S, d] after the final norm. Queries go in blocks of
        BAND_CHUNK decisions, each over its own keys and the window - 1 decisions before it."""
        g, t, s, d = h.shape
        w = self.cfg.window
        c = min(t, BAND_CHUNK)
        nb = -(-t // c)
        tp, p = nb * c, (w - 1 if nb > 1 else 0)  # padded length; key decisions before a block
        kl = c + p
        if tp > t:
            h = torch.cat([h, h.new_zeros(g, tp - t, s, d)], dim=1)
        back = torch.arange(c, device=h.device)[:, None] + p - torch.arange(kl, device=h.device)[None]  # [c, kl]
        first = torch.arange(nb, device=h.device)[:, None, None] * c - p + torch.arange(kl, device=h.device)  # key decision
        allowed = (back >= 0) & (back < w) & (first >= 0)  # [nb, c, kl]
        allowed = allowed.repeat_interleave(s, 1).repeat_interleave(s, 2).repeat(g, 1, 1)[:, None]  # [G * nb, 1, cS, klS]
        dec = torch.arange(tp, device=h.device).repeat_interleave(s)
        x = h.flatten(1, 2)
        for block in self.blocks:
            q, k, v = block._qkv(x, dec[None])  # [G, H, tp S, ch]
            hh, ch = q.shape[1], q.shape[-1]
            q = q.view(g, hh, nb, c * s, ch).transpose(1, 2).flatten(0, 1)
            if nb > 1:
                k, v = (F.pad(z, (0, 0, p * s, 0)).unfold(2, kl * s, c * s).permute(0, 2, 1, 4, 3).flatten(0, 1) for z in (k, v))
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)  # [G * nb, H, cS, ch]
            x = block._finish(x, a.view(g, nb, hh, c * s, ch).transpose(1, 2).reshape(g, hh, tp * s, ch))
        return self.final(x).view(g, tp, s, d)[:, :t]

    def _transformer(self, x: Tensor, seq: Tensor, need: Tensor | None = None) -> Tensor:
        """Tokens [N, S, d] and games `seq` [G, T] (row numbers, oldest first, -1 = padding) -> [N, S, d]: each
        decision's tokens after the blocks. Rolling: a game is cut into entries, its first `window` decisions
        together, then one entry per later decision, ending at it. Sliding: each game is passed once (padding only
        at its end). Rows outside `need` [N] are left at zero."""
        w = self.cfg.window
        want = seq >= 0
        if need is not None:
            want = want & need[seq.clamp_min(0)]
        out = torch.zeros_like(x)
        if self.cfg.attention == "sliding":  # whole games, up to their last needed decision
            keep = want.any(-1)
            seq, want = seq[keep], want[keep]
            if len(seq):
                t = int(want.any(0).nonzero().max()) + 1
                seq, want = seq[:, :t], want[:, :t]
                out[seq[want]] = self._band(x[seq.clamp_min(0)])[want]
            return out
        if seq.shape[1] > w:
            wins, each = seq.unfold(1, w, 1), want.unfold(1, w, 1)  # [G, K, w]
            first, take = wins[:, 0], each[:, 0]
            later = wins[:, 1:][each[:, 1:, -1]]  # [E, w]: read at their last decision only
            if len(later):
                out[later[:, -1]] = self._windows(x[later], later >= 0, last_only=True)
        else:
            first, take = seq, want
        keep = take.any(-1)
        first, take = first[keep], take[keep]
        if len(first):
            out[first[take]] = self._windows(x[first.clamp_min(0)], first >= 0)[take]
        return out

    def _transformer_step(self, x: Tensor, cache: Cache, slots: Tensor) -> Tensor:
        """The same for the newest decision of each slot, from `cache`, which then takes this decision. While a
        slot's window still starts at its game's first decision only the newest decision is passed, over the kept
        keys and values; after that the whole window is passed, from the kept tokens."""
        w, s = self.cfg.window, x.shape[1]
        count = cache.count[slots]
        if self.cfg.attention == "sliding":
            return self._slide_step(x, cache, slots, count)
        young = count < w
        out = torch.empty_like(x)
        if young.any():
            sl, c, h = slots[young], count[young], x[young]
            m = int(c.max())  # the most earlier decisions any of them has
            ok = (torch.arange(m, device=x.device)[None] < c[:, None]).repeat_interleave(s, dim=1)
            store = c < cache.size  # a later decision of the game will read these
            for layer, block in enumerate(self.blocks):
                h, k, v = block.step(h, c, cache.keys[sl, layer, :, :m].flatten(2, 3), cache.values[sl, layer, :, :m].flatten(2, 3), ok)
                cache.keys[sl[store], layer, :, c[store]] = k[store]
                cache.values[sl[store], layer, :, c[store]] = v[store]
            out[young] = self.final(h)
        if not young.all():
            old = ~young
            sl, c = slots[old], count[old]
            ring = (c[:, None] + torch.arange(cache.size, device=x.device)[None]) % cache.size  # oldest first
            window = torch.cat([cache.tokens[sl[:, None], ring][:, cache.size - (w - 1) :], x[old][:, None]], dim=1)
            out[old] = self._windows(window, torch.ones(window.shape[:2], dtype=torch.bool, device=x.device), last_only=True)
        cache.push(slots, x)
        return out

    def _slide_step(self, x: Tensor, cache: Cache, slots: Tensor, count: Tensor) -> Tensor:
        """Sliding: the newest decision alone over every block's ring of the last window - 1 decisions' keys and
        values; its own then replace the oldest."""
        s, held = x.shape[1], self.cfg.window - 1
        ok = (torch.arange(cache.size, device=x.device)[None] < count.clamp_max(held)[:, None]).repeat_interleave(s, dim=1)
        at = count % cache.size
        h = x
        for layer, block in enumerate(self.blocks):
            h, k, v = block.step(h, count, cache.keys[slots, layer].flatten(2, 3), cache.values[slots, layer].flatten(2, 3), ok)
            if held:
                cache.keys[slots, layer, :, at] = k
                cache.values[slots, layer, :, at] = v
        cache.push(slots, x)
        return self.final(h)

    # Outputs -----------------------------------------------------------------------------------------------------
    def _action_vectors(self, pokemon: Tensor, moves: Tensor, bench: Tensor, move_net, switch_net) -> Tensor:
        """[N, d] acting Pokemon, [N, 4, d] its move slots, [N, 3, d] its side's rows -> [N, 11, act]:
        4 moves, the same 4 with Mega, 3 switches."""
        p = pokemon[:, None].expand(-1, MOVE_SLOTS, -1)
        zero = moves.new_zeros(*moves.shape[:2], 1)
        plain = move_net(torch.cat([p, moves, zero], dim=-1))
        mega = move_net(torch.cat([p, moves, zero + 1], dim=-1))
        return torch.cat([plain, mega, switch_net(bench)], dim=1)

    def forward(self, b: dict, seq: Tensor | None = None, memory: Cache | None = None, slots: Tensor | None = None,
                need: Tensor | None = None) -> dict:  # fmt: skip
        """Reads only the keys in INPUTS. History: `seq` [G, T] lists the batch rows of each game, oldest first
        (training; `need` [N] marks the rows whose outputs are used, the others are not computed); or `memory`,
        a Cache with one slot per row (step-by-step play, which adds this decision to it). With neither, every
        row is a game's first decision."""
        x, moves = self.embed(b)
        if memory is not None:
            x = self._transformer_step(x, memory, slots)
        else:
            x = self._transformer(x, torch.arange(len(x), device=x.device)[:, None] if seq is None else seq, need)
        pokemon = x[:, 1 : 1 + ROWS]
        n = x.shape[0]
        state = x[:, FIELD]

        # our active: whichever of rows 0-2 is marked (row 0 when none is: all three fainted)
        active = b["rows"][:, :OWN_ROWS, self.layout.is_active].argmax(-1)
        at = torch.arange(n, device=x.device)
        u_own = self._action_vectors(pokemon[at, active], moves[at, active], pokemon[:, :OWN_ROWS], self.own_move, self.own_switch)
        u_opp = self._action_vectors(pokemon[:, OPP_ACTIVE], moves[:, OPP_ACTIVE], pokemon[:, OWN_ROWS:], self.opp_move, self.opp_switch)

        pad = ACTIONS - REAL_ACTIONS  # entries 11-13: never legal on either side
        scale = self.cfg.act**-0.5
        opp_logits = F.pad((self.opp_query(state)[:, None] * u_opp).sum(-1) * scale, (0, pad))
        p_opp, opp_logp, prior_all_zero = decide.opp_distribution(opp_logits, b["opp_prior"].float(), self.cfg.max_prob)

        raw = (
            self.base(state)[:, :, None]
            + self.a_bias(u_own)
            + self.b_bias(u_opp).transpose(1, 2)
            + (self.pair(u_own) @ u_opp.transpose(1, 2)) * scale
        )  # [N, 11, 11]
        raw = F.pad(raw, (0, pad, 0, pad))
        value_raw = self.value(state)[:, 0]
        bounded = self.cfg.bounded
        matrix, value = (torch.tanh(raw), torch.tanh(value_raw)) if bounded else (raw, value_raw)
        score = decide.expected_score(matrix, p_opp.detach() if self.cfg.detach_opp else p_opp)
        tau = self.temperature()
        pi, legal, no_legal = decide.policy(score, b["mask"], tau, self.cfg.max_prob)
        return {
            **({"matrix_raw": raw, "value_raw": value_raw} if bounded else {}),  # before tanh, for the loss
            "opp_logits": opp_logits,
            "opp_scores": opp_logp,  # log-probabilities over their 14 actions; -inf where opp_prior is 0
            "p_opp": p_opp,
            "prior_all_zero": prior_all_zero,
            "matrix": matrix,
            "score": score,  # [N, 14] expected outcome of each of our actions
            "scores": torch.where(legal, score / tau, torch.full_like(score, decide.NEG_INF)),  # the policy's logits
            "pi": pi,
            "legal": legal,
            "no_legal": no_legal,
            "value": value,
        }

    # Acting ------------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def act(self, b: dict, greedy: bool = False, generator: torch.Generator | None = None,
            memory: Cache | None = None, slots: Tensor | None = None) -> dict:  # fmt: skip
        """One decision per row. Calling again with a smaller mask (a refused choice) gives the best of the rest
        and is one more step of the cache."""
        out = self.forward(b, memory=memory, slots=slots)
        out["action"], out["logp"] = decide.choose(out["pi"], out["legal"], greedy, generator)
        return out

    @property
    def reach(self) -> int:
        """Earlier decisions that can change a decision's outputs: window - 1, or with sliding attention that in
        every block."""
        back = self.cfg.window - 1
        return back * max(self.cfg.layers, 1) if self.cfg.attention == "sliding" else back

    def temperature(self) -> Tensor:
        return self.log_tau.clamp(LOG_TAU_MIN, LOG_TAU_MAX).exp()

    def describe(self) -> dict:
        """Parameter counts by part and multiply-adds per decision, from the layer sizes."""
        count = lambda *mods: sum(p.numel() for m in mods for p in (m.parameters() if isinstance(m, nn.Module) else [m]))  # noqa: E731
        parts = {
            "embeddings": count(self.species, self.item, self.ability, self.move),
            "encoders": count(self.slot_net, self.slot_pos, self.empty_slot, self.pokemon_net, self.moves_to_pokemon,
                              self.field_net, self.last_net, self.token_type, *self._matchup_parts()),  # fmt: skip
            "transformer": count(self.blocks, self.final),
            "action_vectors": count(self.own_move, self.opp_move, self.own_switch, self.opp_switch),
            "opponent_head": count(self.opp_query),
            "matrix_head": count(self.pair, self.a_bias, self.b_bias, self.base, self.log_tau),
            "value_head": count(self.value),
        }
        total = sum(p.numel() for p in self.parameters())
        assert total == sum(parts.values())
        return {"config": asdict(self.cfg), "parameters": total, "parts": parts, "multiply_adds": self.multiply_adds()}

    def _matchup_parts(self) -> list:
        if not self.cfg.matchups:
            return []
        return [self.matchup_net, self.matchup_type, self.matchup_own, self.matchup_opp]

    def multiply_adds(self) -> dict:
        """Multiplications per decision in step-by-step play, from the layer sizes: every Linear counts inputs x
        outputs per token it is applied to; attention counts its two products. `first` and `last_reused` are a
        game's first decision and its `window`-th, which pass the newest decision alone; `total` is any later
        decision, which passes the whole window (the last block for the newest decision only) when rolling, the
        newest decision alone when sliding."""
        lin = lambda m: sum(layer.in_features * layer.out_features for layer in m.modules() if isinstance(layer, nn.Linear))  # noqa: E731
        cfg, d, act = self.cfg, self.cfg.d, self.cfg.act
        enc = (ROWS * MOVE_SLOTS * lin(self.slot_net) + ROWS * (lin(self.pokemon_net) + lin(self.moves_to_pokemon))
               + lin(self.field_net) + lin(self.last_net))  # fmt: skip
        if cfg.matchups:
            enc += MATCHUPS * lin(self.matchup_net)
        tokens = self.tokens
        block = self.blocks[0]
        per_token = lin(block.qkv) + lin(block.proj) + lin(block.gate_up) + lin(block.down)
        w = cfg.window

        def reused(decisions: int) -> int:  # the newest decision over `decisions` in view
            return cfg.layers * (tokens * per_token + 2 * tokens * tokens * decisions * d)

        whole = tokens * w * per_token + 2 * tokens * tokens * (w * (w + 1) // 2) * d  # one block, every token
        tail = tokens * w * lin(block.qkv) + tokens * (per_token - lin(block.qkv)) + 2 * tokens * tokens * w * d
        later = reused(w) if cfg.attention == "sliding" else (cfg.layers - 1) * whole + tail
        heads = (2 * 2 * MOVE_SLOTS * lin(self.own_move) + 2 * OWN_ROWS * lin(self.own_switch) + lin(self.opp_query)
                 + REAL_ACTIONS * (act + lin(self.pair) + lin(self.a_bias) + lin(self.b_bias))
                 + REAL_ACTIONS * REAL_ACTIONS * act + lin(self.base) + lin(self.value))  # fmt: skip
        return {"encoders": enc, "transformer": later, "heads": heads, "total": enc + later + heads,
                "first": enc + reused(1) + heads, "last_reused": enc + reused(w) + heads}  # fmt: skip


@torch.no_grad()
def replay(net: Net, memory: Cache, slots: list[int], histories: list[dict], device=None) -> int:
    """The cache of each slot made again from scratch: slot i is reset and takes histories[i], a dict of input
    arrays [T_i, ...] (its game's earlier decisions, oldest first). A history shorter than the window is stepped
    through, which also makes its keys and values; a longer one needs its tokens only (rolling; with sliding
    attention every history is stepped through). -> decisions passed."""
    memory.reset(slots)
    lengths = [len(h["mask"]) for h in histories]
    sliding = net.cfg.attention == "sliding"
    for k in range(max(lengths, default=0)):
        rows = [i for i, n in enumerate(lengths) if n > k]
        b = {key: torch.stack([torch.as_tensor(histories[i][key][k]) for i in rows]).to(device) for key in INPUTS}
        x = net.embed(b)[0]
        sl = torch.as_tensor([slots[i] for i in rows], dtype=torch.long, device=device)
        short = torch.as_tensor([sliding or lengths[i] < net.cfg.window for i in rows], dtype=torch.bool, device=x.device)
        if short.any():
            net._transformer_step(x[short], memory, sl[short])
        if not short.all():
            memory.push(sl[~short], x[~short])
    return sum(lengths)


def inputs(batch, device: torch.device | str | None = None) -> dict:
    """The model's inputs from a dict or a champions_gym.Tensors (numpy or torch), as tensors on `device`."""
    import numpy as np

    out = {}
    for k in INPUTS:
        v = batch[k] if isinstance(batch, dict) else getattr(batch, k)
        v = v if isinstance(v, Tensor) else torch.from_numpy(np.ascontiguousarray(v))
        out[k] = v.to(device) if device is not None else v
    return out

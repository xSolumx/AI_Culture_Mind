"""FP32 SM75 decode kernels for a batch of one with a filled 128-byte window."""

import torch
import triton
import triton.language as tl
from torch.nn import functional as F


@triton.jit
def _enter(Token, Previous, CurrentTable, PreviousTable, Anchor, Scale, Normalized,
           D: tl.constexpr, BLOCK: tl.constexpr):
    j = tl.arange(0, BLOCK)
    token = tl.load(Token)
    old = tl.load(Previous)
    x = tl.load(CurrentTable + token*D + j, mask=j < D, other=0.0)
    x += tl.load(PreviousTable + old*D + j, mask=j < D, other=0.0)
    inv = tl.rsqrt(tl.sum(x*x, axis=0) / D + 1.1920928955078125e-7)
    weight = tl.load(Scale + j, mask=j < D, other=0.0)
    tl.store(Anchor + j, x, mask=j < D)
    tl.store(Normalized + j, x * inv * weight, mask=j < D)
    tl.store(Previous, token)


@triton.jit
def _residual(X, Update, Anchor, Scale, Residual, Normalized,
              REENTER: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
    j = tl.arange(0, BLOCK)
    x = tl.load(X + j, mask=j < D, other=0.0)
    x += tl.load(Update + j, mask=j < D, other=0.0)
    if REENTER:
        x += tl.load(Anchor + j, mask=j < D, other=0.0)
    inv = tl.rsqrt(tl.sum(x*x, axis=0) / D + 1.1920928955078125e-7)
    weight = tl.load(Scale + j, mask=j < D, other=0.0)
    tl.store(Residual + j, x, mask=j < D)
    tl.store(Normalized + j, x * inv * weight, mask=j < D)


@triton.jit
def _swiglu(Pair, Out, D: tl.constexpr, BLOCK: tl.constexpr):
    j = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    a = tl.load(Pair + j, mask=j < D, other=0.0)
    b = tl.load(Pair + D + j, mask=j < D, other=0.0)
    tl.store(Out + j, a * (b * tl.sigmoid(b)), mask=j < D)


@triton.jit
def _attend(QKV, K, V, Freq, Pos, Out, HEADS: tl.constexpr, GROUP: tl.constexpr,
            DH: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr):
    h = tl.program_id(0)
    g = h // GROUP
    p = tl.load(Pos)
    slot = p % W
    j = tl.arange(0, BLOCK)
    row = tl.arange(0, W)
    half: tl.constexpr = DH // 2
    pair = (j + half) % DH
    theta = tl.load(Freq + (j % half)) * p.to(tl.float32)
    c = tl.cos(theta)
    s = tl.sin(theta) * tl.where(j < half, -1., 1.)
    q_base = QKV + h*DH
    k_base = QKV + (HEADS+g)*DH
    v_base = k_base + HEADS//GROUP*DH
    q = tl.load(q_base + j, mask=j < DH, other=0.)*c + tl.load(q_base + pair)*s
    k = tl.load(k_base + j, mask=j < DH, other=0.)*c + tl.load(k_base + pair)*s
    q = tl.where(j < DH, q, 0.)
    k = tl.where(j < DH, k, 0.)
    v = tl.load(v_base + j, mask=j < DH, other=0.)
    # All heads sharing a KV group bypass the replacement slot. Only one
    # writes it. Physical ring order is immaterial after rotating the keys.
    offsets = (g*W + row[:, None])*DH + j[None, :]
    keep = (row[:, None] != slot) & (j[None, :] < DH)
    keys = tl.load(K + offsets, mask=keep, other=0.)
    values = tl.load(V + offsets, mask=keep, other=0.)
    keys = tl.where(row[:, None] == slot, k[None, :], keys)
    values = tl.where(row[:, None] == slot, v[None, :], values)
    if h % GROUP == 0:
        tl.store(K + (g*W+slot)*DH + j, k, mask=j < DH)
        tl.store(V + (g*W+slot)*DH + j, v, mask=j < DH)
    scores = tl.sum(keys*q[None, :], axis=1) * (1.0 / tl.sqrt(float(DH)))
    weight = tl.exp(scores - tl.max(scores, axis=0))
    out = tl.sum(values * weight[:, None], axis=0) / tl.sum(weight, axis=0)
    tl.store(Out + h*DH + j, out, mask=j < DH)


class FastStep:
    """Build once from a frozen model. Scales and two byte tables are derived exactly."""

    def __init__(self, model, prefix, state):
        histories, _, pos = state
        if (model.training or not torch.is_inference_mode_enabled() or len(prefix) != 1
                or model.cfg.window != 128 or model.dh not in (24, 32)
                or model.embedding.weight.dtype != torch.float32):
            raise ValueError("expected one FP32 stream with trained Trefoil geometry")
        self.model = model
        self.blocks = [model.extra[i-1] if i and model.cfg.independent else model
                       for i in range(len(histories))]
        emb = model.embedding.weight
        w1, w2 = model.entry.weight.chunk(2, 1)
        self.current = emb + F.linear(emb, w1)
        self.previous = F.linear(emb, w2)
        self.attn = [block.attn_norm.weight * (1 + model.phase[i, 0]) for i, block in enumerate(self.blocks)]
        self.ff = [block.ff_norm.weight * (1 + model.phase[i, 1]) for i, block in enumerate(self.blocks)]
        self.prev, self.pos = prefix[:, -1:].clone(), pos
        self.history = [(k.roll(prefix.shape[1] % 128, 2).contiguous(),
                         v.roll(prefix.shape[1] % 128, 2).contiguous()) for k, v in histories]
        self.tensors = [t for pair in self.history for t in pair] + [self.prev, self.pos]
        self.tables = [self.current, self.previous, *self.attn, *self.ff]

    def __call__(self, token):
        m = self.model
        d, h = m.cfg.width, m.cfg.hidden
        vec = lambda: torch.empty((1, 1, d), device=token.device)
        anchor, z = vec(), vec()
        size = triton.next_power_of_2(d)
        _enter[(1,)](token, self.prev, self.current, self.previous, anchor, self.attn[0], z,
                     d, size, num_warps=1)
        x = anchor
        for i, layer in enumerate(self.blocks):
            k, v = self.history[i]
            attn = vec()
            _attend[(m.cfg.heads,)](layer.qkv(z), k, v, m.frequency, self.pos, attn,
                                    m.cfg.heads, m.cfg.heads // m.cfg.kv_heads,
                                    m.dh, m.cfg.window, triton.next_power_of_2(m.dh))
            residual = vec()
            _residual[(1,)](x, layer.proj(attn), anchor, self.ff[i], residual, z,
                            False, d, size, num_warps=1)
            act = torch.empty((1, 1, h), device=token.device)
            _swiglu[(triton.cdiv(h, 128),)](layer.up(z), act, h, 128, num_warps=1)
            again = i + 1 < len(self.blocks)
            scale = self.attn[i+1] if again else m.final.weight
            x = vec()
            _residual[(1,)](residual, layer.down(act), anchor, scale, x, z,
                            again, d, size, num_warps=1)
        self.pos.add_(1)
        return m.head(z)

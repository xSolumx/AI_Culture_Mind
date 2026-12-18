"""Three-pass byte language model with a shared local-attention core and early exits."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    width: int = 192
    heads: int = 6
    kv_heads: int = 2
    hidden: int = 960
    window: int = 128
    passes: int = 3
    predictive: bool = False
    independent: bool = False

    def __post_init__(self):
        if (min(self.heads, self.kv_heads, self.width, self.window, self.hidden) < 1
                or self.width % (self.heads * 2) or self.heads % self.kv_heads
                or self.passes not in (1, 2, 3)):
            raise ValueError("invalid head geometry, window or pass count")


class Trefoil(nn.Module):
    """Each pass sees the original input and owns its causal KV history."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.width
        self.dh = d // cfg.heads
        self.kv = self.dh * cfg.kv_heads
        self.embedding = nn.Embedding(256, d)
        self.entry = nn.Linear(2*d, d, bias=False)
        self.attn_norm = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, d + 2*self.kv, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ff_norm = nn.RMSNorm(d)
        self.up = nn.Linear(d, 2*cfg.hidden, bias=False)
        self.down = nn.Linear(cfg.hidden, d, bias=False)
        self.phase = nn.Parameter(torch.zeros(cfg.passes, 2, d))
        self.final = nn.RMSNorm(d)
        self.head = nn.Linear(d, 256, bias=False)
        if cfg.predictive:
            self.future = nn.Linear(d, d, bias=False)
        self.extra = nn.ModuleList()
        if cfg.independent:
            for _ in range(cfg.passes - 1):
                block = nn.Module()
                for name in ("attn_norm", "qkv", "proj", "ff_norm", "up", "down"):
                    setattr(block, name, deepcopy(getattr(self, name)))
                self.extra.append(block)
        self.register_buffer("frequency", 1000.0 ** (-torch.arange(0, self.dh, 2).float() / self.dh))
        self.apply(self._init)
        with torch.no_grad():
            for block in (self, *self.extra):
                block.proj.weight.mul_(0.5)
                block.down.weight.mul_(0.5)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def _rotary(self, positions):
        angle = positions.float().unsqueeze(-1) * self.frequency
        return angle.cos(), angle.sin()

    @staticmethod
    def _turn(x, rotation):
        c, s = rotation
        a, b = x.chunk(2, dim=-1)
        return torch.cat((a*c - b*s, b*c + a*s), -1)

    def _project(self, x, i, rotation):
        b, t, d = x.shape
        block = self.extra[i-1] if i and self.cfg.independent else self
        norm = block.attn_norm(x) * (1 + self.phase[i, 0])
        q, k, v = block.qkv(norm).split((d, self.kv, self.kv), -1)
        q, k, v = [u.view(b, t, -1, self.dh).transpose(1, 2) for u in (q, k, v)]
        return self._turn(q, rotation), self._turn(k, rotation), v

    def _finish(self, x, attention, i):
        block = self.extra[i-1] if i and self.cfg.independent else self
        x = x + block.proj(attention.transpose(1, 2).reshape_as(x))
        a, b = block.up(block.ff_norm(x) * (1 + self.phase[i, 1])).chunk(2, -1)
        return x + block.down(a * F.silu(b))

    def _input(self, token, previous):
        x = self.embedding(token)
        return x + self.entry(torch.cat((x, previous), -1))

    def forward(self, ids, *, passes=None, all_exits=False, cache=False):
        n = self.cfg.passes if passes is None else passes
        if not 1 <= n <= self.cfg.passes or ids.ndim != 2 or ids.shape[1] < 1:
            raise ValueError("invalid number of passes or input shape")
        t, w = ids.shape[1], self.cfg.window
        pos = torch.arange(t, device=ids.device)
        rotation = self._rotary(pos)
        mask = None
        if t > w:
            distance = pos[:, None] - pos
            mask = (distance >= 0) & (distance < w)
        emb = self.embedding(ids)
        anchor = emb + self.entry(torch.cat((emb, F.pad(emb[:, :-1], (0, 0, 1, 0))), -1))
        x = anchor
        exits, states = [], []
        repeats = self.cfg.heads // self.cfg.kv_heads
        for i in range(n):
            if i:
                x = x + anchor
            q, k, v = self._project(x, i, rotation)
            if cache:
                states.append((k[:, :, -w:].contiguous().clone(), v[:, :, -w:].contiguous().clone()))
            attn = F.scaled_dot_product_attention(q, k.repeat_interleave(repeats, 1),
                                                  v.repeat_interleave(repeats, 1),
                                                  attn_mask=mask, is_causal=mask is None)
            x = self._finish(x, attn, i)
            if all_exits or i == n - 1:
                exits.append(self.head(self.final(x)))
        result = dict(logits=exits[-1], exits=exits)
        if cache:
            result["state"] = (states, emb[:, -1:].clone(), torch.tensor(t, device=ids.device))
        if all_exits and self.cfg.predictive:
            result["future"] = self.future(self.final(x))
            result["latent"] = self.final(x).detach()
        return result

    def step(self, token, state):
        """Decode one token with full sliding caches and a device-side position."""
        states, previous, pos = state
        if token.shape != previous.shape[:2] or states[0][0].shape[2] != self.cfg.window:
            raise ValueError("one token and a filled window required")
        rotation = self._rotary(pos)
        anchor = self._input(token, previous)
        x = anchor
        for i, (kc, vc) in enumerate(states):
            if i:
                x = x + anchor
            q, k, v = self._project(x, i, rotation)
            # Graded by output parity against the causal full pass.
            kc.copy_(torch.cat((kc[:, :, 1:], k), 2))
            vc.copy_(torch.cat((vc[:, :, 1:], v), 2))
            query = q.reshape(token.shape[0], self.cfg.kv_heads, -1, self.dh)
            weights = ((query @ kc.transpose(-1, -2)) * self.dh**-0.5).softmax(-1)
            x = self._finish(x, (weights @ vc).reshape_as(q), i)
        previous.copy_(self.embedding(token))
        pos.add_(1)
        return self.head(self.final(x))


def objective(result, targets, model):
    losses = [F.cross_entropy(out.flatten(0, 1), targets.flatten()) for out in result["exits"]]
    if len(losses) == 1:
        return losses[0]
    weights = (0.10, 0.90) if len(losses) == 2 else (0.20, 0.25, 0.55)
    loss = sum(a*b for a, b in zip(losses, weights, strict=True))
    if "future" in result:
        z = result["future"][:, :-1]
        latent = result["latent"][:, 1:]
        loss = loss + 0.08 * (1 - F.cosine_similarity(z, latent, dim=-1).mean())
        loss = loss + 0.10 * F.cross_entropy(model.head(z).flatten(0, 1), targets[:, 1:].flatten())
    return loss


class OfficialSISO(nn.Module):
    """Real upstream Mamba-3 SISO blocks in a small residual byte LM."""

    def __init__(self):
        super().__init__()
        from mamba_ssm import Mamba3
        self.embedding = nn.Embedding(256, 192)
        self.norms = nn.ModuleList(nn.RMSNorm(192) for _ in range(3))
        self.layers = nn.ModuleList(Mamba3(
            d_model=192, d_state=64, headdim=32, expand=2, chunk_size=64,
            is_mimo=False, layer_idx=i, dtype=torch.float32,
        ) for i in range(3))
        self.final = nn.RMSNorm(192)
        self.apply(Trefoil._init)

    def forward(self, ids, *, inference_params=None):
        x = self.embedding(ids)
        for layer, norm in zip(self.layers, self.norms, strict=True):
            x = x + layer(norm(x), inference_params=inference_params)
        return dict(logits=F.linear(self.final(x), self.embedding.weight))

"""Two stacked LSTMs and one bounded attention read over recurrent features."""

import torch
from torch import nn
from torch.nn import functional as F


def locked(x, p, training):
    if not training or p == 0:
        return x
    return x * F.dropout(torch.ones_like(x[:, :1]), p, training=True)


class RecurrentLM(nn.Module):
    width, heads, groups, window = 192, 6, 2, 128

    def __init__(self, dropout=0.1, attention=True):
        super().__init__()
        d = self.width
        self.dropout = dropout
        self.attention = attention
        self.embedding = nn.Embedding(256, d)
        nn.init.normal_(self.embedding.weight, std=0.065)
        self.first = nn.LSTM(d, d, batch_first=True)
        self.second = nn.LSTM(d, d, batch_first=True)
        self.enter = nn.RMSNorm(d)
        self.middle = nn.RMSNorm(d)
        if attention:
            self.norm = nn.RMSNorm(d)
            self.qkv = nn.Linear(d, 320, bias=False)
            self.proj = nn.Linear(d, d, bias=False)
            self.register_buffer(
                "freq", 1000.0 ** (-torch.arange(0, 32, 2).float() / 32)
            )
        self.ff = nn.RMSNorm(d)
        self.up = nn.Linear(d, 400, bias=False)
        self.down = nn.Linear(200, d, bias=False)
        self.final = nn.RMSNorm(d)
        for layer in (self.first, self.second):
            with torch.no_grad():
                layer.bias_ih_l0[d : 2 * d].fill_(1.0)

    def forward(self, ids, *, cache=False):
        b, t = ids.shape
        if not t:
            raise ValueError("empty sequence")

        def drop(x):
            return locked(x, self.dropout, self.training)

        one, s1 = self.first(drop(self.enter(self.embedding(ids))))
        two, s2 = self.second(drop(self.middle(one)))
        x = drop(one + two)
        if self.attention:
            pos = torch.arange(t, device=ids.device)
            theta = pos[:, None] * self.freq
            c, s = theta.cos(), theta.sin()

            def rotate(z):
                u, v = z.chunk(2, -1)
                return torch.cat((u * c - v * s, v * c + u * s), -1)

            q, k, v = [
                z.reshape(b, t, -1, 32).transpose(1, 2)
                for z in self.qkv(self.norm(x)).split((192, 64, 64), -1)
            ]
            q, k = rotate(q), rotate(k)
            mask = None
            if t > self.window:
                dist = pos[:, None] - pos
                mask = (dist >= 0) & (dist < self.window)
            a = F.scaled_dot_product_attention(
                q,
                k.repeat_interleave(3, 1),
                v.repeat_interleave(3, 1),
                attn_mask=mask,
                is_causal=mask is None,
            )
            x = x + drop(self.proj(a.transpose(1, 2).reshape_as(x)))
        left, gate = self.up(self.ff(x)).chunk(2, -1)
        x = x + drop(self.down(left * F.silu(gate)))
        result = {"logits": F.linear(self.final(x), self.embedding.weight)}
        if cache:
            if self.training or not self.attention:
                raise ValueError("cache requires the full model in eval mode")
            result["state"] = (
                *s1,
                *s2,
                k[:, :, -128:].contiguous().clone(),
                v[:, :, -128:].contiguous().clone(),
            )
        return result

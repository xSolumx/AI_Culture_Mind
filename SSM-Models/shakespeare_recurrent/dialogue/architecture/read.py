"""Same prefix memory and logit correction, fixed or changing query."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..plan.model import WINDOW


class Read(nn.Module):
    def __init__(self):
        super().__init__()
        self.address = nn.Linear(192, 64, bias=False)
        self.values = nn.Embedding(256, 48)
        self.hidden = nn.Linear(192, 48)
        self.combine = nn.Linear(96, 64)
        self.out = nn.Linear(64, 256, bias=False)
        self.drop = nn.Dropout(0.18)
        self.scale = nn.Parameter(torch.tensor(math.log(12.0)))
        self.skip = nn.Parameter(torch.tensor(4.0))
        self.recency = nn.Parameter(torch.tensor(0.2))
        self.register_buffer("age", torch.arange(WINDOW - 1, 0, -1).float().log())
        nn.init.zeros_(self.out.weight)

    def forward(self, h, keys, values, *, adaptive, mask=None):
        # h[:,0] includes the last prefix byte. All successors are visible.
        q = h if adaptive else h[:, :1]
        q = F.normalize(self.address(q), dim=-1)
        k = F.normalize(self.address(keys), dim=-1)
        scores = (q @ k.transpose(1, 2)) * self.scale.exp() - self.recency * self.age
        if mask is not None:
            scores = scores.masked_fill(~mask[:, None], -torch.inf)
        probs = torch.cat(
            (scores, self.skip.expand(*scores.shape[:-1], 1)), dim=-1
        ).softmax(-1)
        v = probs[:, :, :-1] @ self.values(values)
        a = torch.cat((self.hidden(h), v.expand(-1, h.size(1), -1)), dim=2)
        return self.out(self.drop(torch.tanh(self.combine(a))))

"""Endpoint comparisons from genuine Pure Spin actions and a causal last-match read."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from pure_spin8_ssm.torch_backend import spin8_group_actions
from spin8_triality import TRIALITY_REPRESENTATIONS, torch_triality_generators


class AddressModel(nn.Module):
    """One shared dictionary. The padding symbol is an exact identity."""

    def __init__(self, alphabet: int, views: str):
        super().__init__()
        self.reps = {"spin": TRIALITY_REPRESENTATIONS, "vector": ("vector",)}[views]
        self.register_buffer("generators", torch_triality_generators(self.reps))
        self.angles = nn.Parameter(torch.randn(alphabet, 28) * 0.32)
        self.cut = nn.Parameter(torch.tensor(0.0))

    def actions(self):
        active = spin8_group_actions(
            self.angles, self.generators, self.reps, mode="factorized"
        )
        pad = torch.eye(8, device=active.device, dtype=active.dtype)
        return torch.cat([active, pad.expand(1, len(self.reps), 8, 8)])

    def encode(self, words):
        # A shared action is applied to every basis probe. Column-vector convention.
        actions = self.actions()
        product = actions[words[..., 0]]
        for token in words.unbind(-1)[1:]:
            product = actions[token] @ product
        return product.flatten(-3) / (8 * len(self.reps)) ** 0.5

    def logits(self, similarity):
        return 18 * (similarity - self.cut.sigmoid())

    def forward(self, words):
        states = self.encode(words)
        similarity = (states[..., :-1, :] * states[..., -1:, :]).sum(-1)
        return self.logits(similarity)


def last_match(logits):
    """Log probabilities over the latest matching write and a final miss event."""
    log_skip = F.logsigmoid(-logits)
    suffix = F.pad(log_skip.flip(-1).cumsum(-1).flip(-1), (0, 1))
    return torch.cat([F.logsigmoid(logits) + suffix[..., 1:], suffix[..., :1]], -1)


def answer_loss(logits, values, answer):
    # Multiple writes can hold the same value. Sum over them before taking NLL.
    candidates = F.pad(values, (0, 1), value=-1)
    correct = candidates == answer[..., None]
    return -last_match(logits).masked_fill(~correct, -torch.inf).logsumexp(-1).mean()


def latest(matches, values):
    pos = torch.arange(1, matches.size(-1) + 1, device=matches.device)
    index = (matches * pos).amax(-1, keepdim=True)
    return F.pad(values, (1, 0), value=-1).gather(-1, index).squeeze(-1)

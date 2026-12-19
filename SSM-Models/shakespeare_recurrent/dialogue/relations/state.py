"""Learn to bind two local entity IDs from words. Read the resulting graph repeatedly."""

import torch
from torch import nn
from torch.nn import functional as F


def accumulate(write, value):
    """All last-write mixtures in parallel. Include initial mass on unknown."""
    # write [batch, event, address], value [batch, event, entity + 1].
    survival = (1 - write).flip(1).cumprod(1).flip(1)
    keep = F.pad(survival[:, 1:], (0, 0, 0, 1), value=1)
    memory = (write * keep).transpose(1, 2) @ value
    return memory + F.pad(survival[:, 0, :, None], (value.size(-1) - 1, 0))


class Bind(nn.Module):
    def __init__(self, words, verbs):
        super().__init__()
        self.verbs = verbs
        self.reader = nn.Sequential(
            nn.Embedding(words, 16),
            nn.Flatten(-2),
            nn.Linear(48, 48),
            nn.SiLU(),
            nn.Linear(48, 2 + 2 + verbs + 1),
        )

    def encode(self, names, words, cast):
        raw = self.reader(words)
        actor, target, relation, gate = raw.split([2, 2, self.verbs, 1], dim=-1)
        ids = torch.arange(cast + 1, device=names.device)
        pair = (names[..., None] == ids).float()
        src, dst = (
            (x.softmax(-1).unsqueeze(-1) * pair).sum(2) for x in (actor, target)
        )
        strength = relation.softmax(-1) * gate.sigmoid()
        write = strength[..., None] * src[:, :, None, :-1]
        matrix = accumulate(write.flatten(2), dst).unflatten(1, (self.verbs, cast))
        sink = (ids == cast).to(matrix).expand(*matrix.shape[:2], 1, -1)
        return torch.cat([matrix, sink], 2)

    def forward(self, names, words, cast, start, path, reset=False):
        matrix = self.encode(names, words, cast)
        initial = (
            start[:, None] == torch.arange(cast + 1, device=start.device)
        ).float()
        current = initial
        rows = torch.arange(start.shape[0], device=start.device)
        trace = []
        for relation in path.unbind(1):
            query = initial if reset else current
            current = (query[:, None, :] @ matrix[rows, relation]).squeeze(1)
            trace.append(current)
        return torch.stack(trace, 1)

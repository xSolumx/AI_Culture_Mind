"""Causal learned keys. Index i predicts byte i+1. Only j<i may vote."""

from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

DIM = 32
WINDOW = 4096


@contextmanager
def capture(model):
    """Record normalized recurrent features without changing the frozen checkpoint."""
    buf = []
    hook = model.norm.register_forward_hook(lambda _m, _x, y: buf.append(y))
    try:
        yield buf
    finally:
        hook.remove()


def encode(model, ids, policy):
    from pure_f4_delta_ssm_v1_3.dynamic_keys import discover

    with capture(model) as buf:
        logits = model(ids)["logits"]
    bare = logits.log_softmax(-1)
    match = discover(ids, alternatives=True)[0]
    exact = policy(logits, match)
    return buf[0], bare, exact, match


class KeyMemory(nn.Module):
    """A tied context map, a write score and a sentinel for retaining the LM."""

    def __init__(self, fixed=False):
        super().__init__()
        self.project = nn.Linear(192, DIM, bias=False)
        nn.init.orthogonal_(self.project.weight)
        if fixed:
            self.project.requires_grad_(False)
        self.control = nn.Linear(192, 2)
        nn.init.zeros_(self.control.weight)
        nn.init.zeros_(self.control.bias)
        # Initial cosine scale, slope of log distance, source surprise,
        # log probability of the candidate and sentinel intercept.
        self.weights = nn.Parameter(torch.tensor([22.0, 0.32, 0.55, 0.15, 16.0]))

    def features(self, h):
        return F.normalize(self.project(h), dim=-1), self.control(h)

    def pointers(self, encoded, ids, values, surprise, base, idx, *, mode="all"):
        keys, signals = encoded
        scale, decay, write, prior, threshold = self.weights.unbind()
        batch = torch.arange(len(ids), device=ids.device)[:, None]
        distance = idx[:, :, None] - torch.arange(ids.size(1), device=ids.device)
        allowed = (distance > 0) & (distance <= WINDOW)
        if mode in ("same", "different"):
            same = ids[batch, idx][:, :, None] == ids[:, None, :]
            allowed = allowed & (same if mode == "same" else ~same)
        elif mode != "all":
            raise ValueError(mode)
        scores = keys[batch, idx] @ keys.transpose(-1, -2)
        observed = write * surprise.clamp(max=10.0) + signals[:, :, 1]
        scores = (
            scale * scores
            + observed[:, None, :]
            - decay * distance.clamp_min(1).float().log()
        )
        scores = scores + prior * base.gather(
            -1, values[:, None].expand_as(scores)
        ).clamp_min(-15.0)
        scores = scores.masked_fill(~allowed, -torch.inf)
        sentinel = threshold + signals[batch, idx, 0]
        return torch.cat((sentinel.unsqueeze(-1), scores), -1).softmax(-1)

    def loss(self, h, ids, y, surprise, idx, target_lp, base):
        p = self.pointers(self.features(h), ids, y, surprise, base, idx)
        want = y.gather(1, idx)
        prob = p[:, :, 0] * target_lp.exp() + (
            p[:, :, 1:] * (y[:, None, :] == want[:, :, None])
        ).sum(-1)
        return -prob.clamp_min(1e-30).log().mean()

    def read(
        self, h, ids, bare, base, *, mode="all", start=0, block=256, details=False
    ):
        """Return normalized log probabilities from visible inputs only."""
        values = F.pad(ids[:, 1:], (0, 1))
        surprise = -bare.gather(-1, values[..., None]).squeeze(-1)
        enc = self.features(h)
        rows = []
        stats = []
        for i in range(start, ids.shape[1], block):
            idx = torch.arange(
                i, min(i + block, ids.shape[1]), device=ids.device
            ).expand(len(ids), -1)
            lp = base[:, i : i + block]
            p = self.pointers(enc, ids, values, surprise, lp, idx, mode=mode)
            pred = p[:, :, :1] * lp.exp()
            pred = pred.scatter_add(
                2, values[:, None, :].expand_as(p[:, :, 1:]), p[:, :, 1:]
            )
            rows.append(pred.clamp_min(1e-38).log())
            if details:
                cross = ids[:, i : i + block, None] != ids[:, None, :]
                stats.append(
                    torch.stack(
                        (
                            1 - p[:, :, 0],
                            (p[:, :, 1:] * cross).sum(-1),
                            p[:, :, 1:].max(-1).values,
                            p[:, :, 1:].argmax(-1).float(),
                        ),
                        -1,
                    )
                )
        result = torch.cat(rows, 1)
        return (result, torch.cat(stats, 1)) if details else result

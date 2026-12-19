"""A frozen reply view, a causal dialogue encoder and a shared refinement cell."""

import itertools
import re

import torch
from torch import nn
from torch.nn import functional as F

from ..score import turns

DIM = 64
HISTORY = 4
WINDOW = 512
SPAN = 96
ARMS = {"byte1": (1, 0.0), "byte3": (3, 0.0), "jepa1": (1, 0.3), "jepa3": (3, 0.3)}


def examples(text):
    """Return only bodies fully delimited by a following header."""
    events = turns(text)
    result = []
    for (_, end, _), (start, _, _) in itertools.pairwise(events):
        body = text[end:start].rstrip()
        if end >= WINDOW and body:
            result.append((text[end - WINDOW : end], body, end))
    return result


def history(prefix):
    """Oldest visible turn may begin mid-speech. Only use the prefix."""
    prefix = prefix[-WINDOW:]
    marks = turns(prefix)
    if not marks or marks[-1][1] != len(prefix):
        raise ValueError("end the prompt with a speaker label and newline")
    target = marks[-1][2]
    spans = []
    prev = b""
    start = 0
    for pos, end, name in marks:
        body = prefix[start:pos].strip()
        if body:
            spans.append((body, prev))
        start = end
        prev = name
    rows = []
    for body, who in spans[-HISTORY:]:
        mentioned = any(
            re.search(rb"\b" + re.escape(k) + rb"\b", body.lower())
            for k in target.lower().split()
            if len(k) >= 4
        )
        rows.append(
            (
                body,
                [
                    float(who == target),
                    float(bool(who)),
                    float(mentioned),
                    float(body.endswith(b"?")),
                    len(body) / WINDOW,
                ],
            )
        )
    return [(b"", [0.0] * 5)] * (HISTORY - len(rows)) + rows


@torch.no_grad()
def pooled(model, texts):
    """Isolate speeches at recurrent state zero and mask all right padding."""
    if any(not x for x in texts):
        raise ValueError("empty speech")
    device = model.embedding.weight.device
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    result = torch.empty(len(order), 576, device=device)
    i = 0
    while i < len(order):
        size = min(96, len(order) - i)
        while size > 1 and size * len(texts[order[i + size - 1]]) > 12288:
            size //= 2
        js = order[i : i + size]
        i += size
        rows = [torch.tensor(list(texts[j]), dtype=torch.long) for j in js]
        lengths = torch.tensor([len(x) for x in rows], device=device)
        ids = nn.utils.rnn.pad_sequence(rows, batch_first=True).to(device)
        a, _ = model.first(model.enter(model.embedding(ids)))
        b, _ = model.second(model.middle(a))
        x = model.norm(a + b)
        pos = torch.arange(x.size(1), device=device)[None]
        valid = pos < lengths[:, None]

        def pool(mask, x=x):
            return (x * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)

        result[js] = torch.cat(
            [
                pool(valid),
                pool(valid & (pos < 8)),
                pool(valid & (pos >= lengths[:, None] - 8)),
            ],
            -1,
        )
    return result


@torch.no_grad()
def basis(x):
    """Train-only centering and partial whitening, shared by input and target."""
    center = x.mean(0)
    z = (x - center).double()
    values, vec = torch.linalg.eigh((z.T @ z) / len(z))
    projection = vec[:, -DIM:] * values[-DIM:].clamp_min(1e-5).pow(-0.25)
    return center, projection.float()


def transform(x, stats):
    center, projection = stats
    return F.normalize((x - center) @ projection, dim=-1)


@torch.no_grad()
def contexts(model, prefixes, stats):
    spans = [history(p) for p in prefixes]
    # Deduplicate recurrent calls. Missing history maps to zero.
    ids = {
        s: i + 1
        for i, s in enumerate(dict.fromkeys(s for row in spans for s, _ in row if s))
    }
    device = model.embedding.weight.device
    table = torch.zeros(len(ids) + 1, DIM, device=device)
    if ids:
        table[1:] = transform(pooled(model, list(ids)), stats)
    idx = torch.tensor(
        [[ids.get(s, 0) for s, _ in row] for row in spans], device=device
    )
    roles = torch.tensor([[x for _, x in row] for row in spans], device=device)
    return torch.cat([table[idx] * DIM**0.5, roles * 3], -1)


class Planner(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.GRUCell(DIM + 5, DIM)
        self.refine = nn.GRUCell(DIM, DIM)
        self.proj = nn.Linear(DIM, DIM)
        self.ctrl = nn.Linear(DIM, 48, bias=False)
        self.hidden = nn.Linear(192, 48)
        self.out = nn.Linear(48, 256, bias=False)
        self.drop = nn.Dropout(0.18)
        nn.init.zeros_(self.out.weight)

    def forward(self, history, depth):
        if depth < 1:
            raise ValueError("need positive depth")
        state = history.new_zeros(history.size(0), DIM)
        for x in history.unbind(1):
            candidate = self.encode(self.drop(x), state)
            state = torch.where(x.abs().sum(-1, keepdim=True) > 0, candidate, state)
        z = state
        for _ in range(depth):
            z = self.refine(state, z)
        return F.normalize(self.proj(z), dim=-1)

    def residual(self, h, plan):
        g = self.ctrl(plan * DIM**0.5)
        return self.out(self.drop(torch.tanh(self.hidden(h)) * g[:, None]))

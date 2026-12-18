"""Training never receives the world, its order, or target endpoints."""

from __future__ import annotations

import math

import torch

from .model import AddressModel, answer_loss, latest


def train(data, seed, views, device):
    torch.manual_seed(seed)
    model = AddressModel(4, views).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.045, weight_decay=0)
    words, values, answer = (t.to(device) for t in data)
    trace = []
    for i, (x, v, y) in enumerate(zip(words, values, answer)):
        optimizer.param_groups[0]["lr"] = (
            0.001 + 0.044 * (1 + math.cos(math.pi * i / len(words))) / 2
        )
        logits = model(x)
        loss = answer_loss(logits, v, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if i in {0, len(words) // 4, len(words) // 2, len(words) - 1}:
            trace.append(
                {
                    "step": i + 1,
                    "nll": loss.item(),
                    "hard_accuracy": (latest(logits >= 0, v) == y)
                    .float()
                    .mean()
                    .item(),
                }
            )
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError("non-finite checkpoint")
    return model.eval(), trace

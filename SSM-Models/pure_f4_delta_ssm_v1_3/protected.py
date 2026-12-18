"""Compile a working Delta update and sparse key → next-value replacement into one scan."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def previous_valid(
    features: torch.Tensor, cache: torch.Tensor | None, valid: torch.Tensor | None
) -> torch.Tensor:
    """Shift by one real token, including when a pair straddles two calls."""
    first = torch.zeros_like(features[:, :1]) if cache is None else cache[:, :, -1].unsqueeze(1)
    history = torch.cat((first, features[:, :-1]), dim=1)
    if valid is None:
        return history
    positions = torch.arange(1, features.shape[1], device=features.device)
    indices = torch.where(valid[:, :-1], positions, 0).cummax(dim=1).values
    indices = F.pad(indices, (1, 0))
    return history.gather(1, indices.unsqueeze(-1).expand_as(features))


class BindingController(nn.Module):
    """Read by the current token and bind the current payload to its predecessor.

    Admission and slot assignment are discrete in both training and inference.
    Gradients use sigmoid and softmax straight-through estimators. A slot is
    single-owner. Different keys routed to the same slot can overwrite each other.
    """

    def __init__(self, width: int, slots: int, value_dim: int) -> None:
        super().__init__()
        self.slots = slots
        self.address = nn.Linear(width, slots, bias=False)
        self.admission = nn.Linear(2 * width, 1)
        self.payload = nn.Linear(width, value_dim, bias=False)
        self.read_gate = nn.Linear(width, 1)
        # A continuation experiment can opt into a smooth training phase.
        # Inference and the original experiment always use hard replacement.
        self.relaxation = 0.0
        self.reset_admission()

    def reset_admission(self) -> None:
        # Start sparse, scaled to the variance of the two initial projections.
        nn.init.constant_(self.admission.bias, -1.5 * self.admission.in_features * 0.02**2)

    def forward(
        self, working: dict[str, torch.Tensor], features: torch.Tensor,
        cache: torch.Tensor | None, valid: torch.Tensor | None, disabled: bool,
    ) -> dict[str, torch.Tensor]:
        previous = previous_valid(features, cache, valid)
        logits = self.address(previous)
        hard = torch.zeros_like(logits).scatter_(-1, logits.argmax(-1, keepdim=True), 1)
        score = self.admission(torch.cat((previous, features), dim=-1))
        commit = (score > 0).to(score.dtype)
        if self.training and self.relaxation > 0:
            # Start with a 5% continuous write. This lets credit traverse
            # filler while the controller is still learning the task.
            soft = (4 * logits).softmax(dim=-1)
            surrogate = (4 * score).sigmoid()
            relaxed = soft * surrogate
            hard_address = hard * commit
            address = relaxed + (1 - self.relaxation) * (hard_address - relaxed).detach()
        elif torch.is_grad_enabled():
            soft = (4 * logits).softmax(dim=-1)
            surrogate = (4 * score).sigmoid()
            hard = hard + (soft - soft.detach())
            commit = commit + (surrogate - surrogate.detach())
            address = hard * commit
        else:
            address = hard * commit
        # A zero predecessor denotes an empty cache (including leading padding).
        address = address * previous.ne(0).any(dim=-1, keepdim=True)
        query = (4 * self.address(features)).softmax(dim=-1) * self.read_gate(features).sigmoid()
        if disabled:
            address = address * 0
            query = query * 0

        # A = (I - k e^T) diag(retention). Only the first rank erases.
        # Rank two has zero erase and writes one replacement via diagonal reset.
        key = F.pad(F.normalize(working["write_key"], dim=-1), (0, self.slots))
        erase = key * working["erase_gate"].sigmoid()
        write = working["write_gate"].sigmoid()
        read = F.normalize(working["query"], dim=-1) * working["read_gate"].sigmoid()
        return {
            "retention": torch.cat((working["retention"], 1 - address), dim=-1),
            "write_key": torch.stack((key, F.pad(address, (read.shape[-1], 0))), dim=-2),
            "erase_key": torch.stack((erase, torch.zeros_like(erase)), dim=-2),
            "write_value": torch.stack(
                (working["write_value"] * write, self.payload(features)), dim=-2
            ),
            "query": torch.cat((read, query), dim=-1),
            "write_gate": torch.cat((write, address.sum(dim=-1, keepdim=True)), dim=-1),
        }

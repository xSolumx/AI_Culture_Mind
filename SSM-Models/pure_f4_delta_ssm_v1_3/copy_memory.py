"""A bounded byte-copy head with tied address and vocabulary maps."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class CopyConfig:
    vocab_size: int = 256
    protected_slots: int = 4
    value_dim: int = 27
    key_only: bool = False


@dataclass(frozen=True)
class CopyState:
    memory: torch.Tensor
    previous: torch.Tensor


def diagonal_prefix(retain: torch.Tensor, update: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Inclusive affine scan. Pair then reconstruct, with exact resets and no division."""
    if retain.shape[1] == 1:
        return retain, update
    n = retain.shape[1] // 2
    a, b = retain[:, :2*n:2], retain[:, 1::2]
    x, y = update[:, :2*n:2], update[:, 1::2]
    right, values = diagonal_prefix(b * a, b * x + y)
    left = torch.cat((a[:, :1], a[:, 1:] * right[:, :-1]), 1)
    left_values = torch.cat((x[:, :1], x[:, 1:] + a[:, 1:] * values[:, :-1]), 1)
    result = torch.stack((left, right), 2).flatten(1, 2)
    payload = torch.stack((left_values, values), 2).flatten(1, 2)
    if retain.shape[1] % 2:
        last = retain[:, -1:]
        result = torch.cat((result, last * right[:, -1:]), 1)
        payload = torch.cat((payload, update[:, -1:] + last * values[:, -1:]), 1)
    return result, payload


class ByteCopyHead(nn.Module):
    """Store a learned code for the next byte under the current byte's address.

    The same normalized dictionary decodes the retrieved code. All token IDs
    are treated alike. Admission depends on two adjacent input bytes only.
    """

    def __init__(self, config: CopyConfig = CopyConfig()):
        super().__init__()
        if min(config.vocab_size, config.protected_slots, config.value_dim) < 1:
            raise ValueError("copy dimensions must be positive")
        self.config = config
        gates = 1 if config.key_only else 2
        self.routing = nn.Embedding(config.vocab_size, config.protected_slots + gates)
        self.dictionary = nn.Embedding(config.vocab_size, config.value_dim)
        nn.init.normal_(self.routing.weight, std=0.25)
        with torch.no_grad():
            self.routing.weight[:, -gates:].fill_(0.03 / gates)
        self.relaxation = 0.0

    def forward(self, tokens: torch.Tensor, states: list[CopyState] | None = None):
        if tokens.ndim != 2 or tokens.shape[1] < 1:
            raise ValueError("expected nonempty (batch,length) input")
        cfg = self.config
        if states is None:
            previous = torch.zeros_like(tokens[:, :1])
            initial = self.dictionary.weight.new_zeros(
                (tokens.shape[0], cfg.protected_slots, cfg.value_dim)
            )
        else:
            state, = states
            previous, initial = state.previous, state.memory
            if previous.shape != tokens[:, :1].shape or initial.shape != (
                tokens.shape[0], cfg.protected_slots, cfg.value_dim
            ):
                raise ValueError("invalid copy cache")
        routed = self.routing(torch.cat((previous, tokens), dim=1))
        logits = routed[..., :cfg.protected_slots]
        score = routed[:, :-1, cfg.protected_slots:cfg.protected_slots + 1]
        if not cfg.key_only:
            score = score + routed[:, 1:, -1:]
        # Start with small continuous assignments. Ramp to discrete updates.
        # Keep a nonzero derivative for closed gates during training.
        soft = (4 * logits).softmax(dim=-1)
        hard = torch.zeros_like(soft).scatter_(-1, logits.argmax(-1, keepdim=True), 1)
        smooth_gate = score.clamp(0, 1)
        hard_gate = (score >= 0.5).to(score.dtype)
        if self.training:
            smooth_gate = score + (smooth_gate - score).detach()
            hard_gate = torch.lerp(hard_gate, smooth_gate.detach(), self.relaxation) + (
                smooth_gate - smooth_gate.detach()
            )
            hard = torch.lerp(hard, soft.detach(), self.relaxation) + (soft - soft.detach())
        weights = hard[:, :-1] * hard_gate
        if states is None:
            weights = torch.cat((torch.zeros_like(weights[:, :1]), weights[:, 1:]), dim=1)
        codes = F.normalize(self.dictionary.weight, dim=-1)
        write = weights[..., None] * F.embedding(tokens, codes).unsqueeze(-2)
        decay, bias = diagonal_prefix(1 - weights[..., None], write)
        memory = decay * initial[:, None] + bias
        read = (memory * soft[:, 1:, :, None]).sum(dim=-2)
        result = CopyState(memory[:, -1].clone(), tokens[:, -1:].clone())
        return {"logits": 16 * F.linear(read, codes), "states": [result]}


class CopyDeltaLM(nn.Module):
    """Combine local Delta and a single shared byte-copy head at the logits."""

    def __init__(self, backbone: nn.Module, *, pointer: bool = False):
        super().__init__()
        self.backbone = backbone
        self.config = CopyConfig(vocab_size=backbone.config.vocab_size, key_only=pointer)
        self.copy_head = ByteCopyHead(self.config)
        self.strength = nn.Embedding(self.config.vocab_size, 1)
        nn.init.constant_(self.strength.weight, -1.4)

    @property
    def cache_scalars(self) -> int:
        # Includes one int64 previous ID. Count bytes separately for reporting.
        return self.backbone.cache_scalars + self.config.protected_slots * self.config.value_dim + 1

    def forward(self, tokens: torch.Tensor, states=None):
        if states is not None and len(states) != len(self.backbone.blocks) + 1:
            raise ValueError("expected backbone state and a final copy state")
        local = self.backbone(tokens, None if states is None else states[:-1])
        copy = self.copy_head(tokens, None if states is None else states[-1:])
        mixing = self.strength(tokens)
        if self.config.key_only:
            # The copy channel has its own normalized probability mass.
            # A novel value need never earn a large backbone logit.
            logits = torch.logaddexp(
                F.logsigmoid(-mixing) + local["logits"].log_softmax(-1),
                F.logsigmoid(mixing) + copy["logits"].log_softmax(-1),
            )
        else:
            logits = local["logits"] + mixing.sigmoid() * copy["logits"]
        return {"logits": logits, "states": local["states"] + copy["states"]}

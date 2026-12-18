"""Causal suffix matching and a learned, identity-independent copy decision."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class KeyState:
    history: torch.Tensor  # Raw bytes, no projected KV cache.


@dataclass(frozen=True)
class Match:
    value: torch.Tensor
    length: torch.Tensor
    distance: torch.Tensor
    previous_count: torch.Tensor
    alternatives: torch.Tensor | None = None


def _decode(seq, window, order, alternatives):
    """Single successor query in O(window * order) work without a sort."""
    size = seq.shape[1]
    # Compare windows ending at each earlier position, newest byte first.
    past = F.pad(seq[:, :-1], (order - 1, 0), value=-1).unfold(1, order, 1)
    current = F.pad(seq[:, -order:], (max(order - size, 0), 0), value=-2)
    equal = (past == current[:, None]).flip(-1).long().cumprod(-1)
    equal = equal[:, -window:]
    pos = torch.arange(size - equal.shape[1], size, device=seq.device)
    last = (equal * pos[None, :, None]).amax(1)
    freq = equal.sum(1).clamp_max(3)
    values = seq.gather(1, last).masked_fill(last == 0, 0)
    distances = torch.where(last > 0, size - last, 0)
    length = (last > 0).sum(1, keepdim=True)
    index = (length - 1).clamp_min(0)
    options = torch.stack((values, distances, freq), -1)[:, None] if alternatives else None
    return Match(values.gather(1, index), length, distances.gather(1, index),
                 freq.gather(1, index).clamp_max(2), options)


def discover(tokens: torch.Tensor, state: KeyState | None = None, *,
             window: int = 4096, order: int = 6, alternatives: bool = False) -> tuple[Match, KeyState]:
    """Most recent previous occurrence of the longest matching byte suffix.

    Pack each order losslessly in int64. Stable sorting groups identical
    suffixes by time. The preceding element in that group is the last match,
    and its successor is already visible at this prediction position.
    """
    if not 1 <= order <= 7 or window < 1:
        raise ValueError("order must be in 1..7 and window positive")
    if tokens.ndim != 2 or not tokens.shape[1] or tokens.dtype != torch.long:
        raise ValueError("expected nonempty int64 (batch, length) byte IDs")
    if state is not None:
        if (state.history.ndim != 2 or state.history.shape[0] != tokens.shape[0]
                or state.history.dtype != torch.uint8 or state.history.shape[1] > window + order - 1):
            raise ValueError("invalid byte history")
        seq = torch.cat((state.history.long(), tokens), 1)
    else:
        seq = tokens
    cache = seq[:, -(window + order - 1):].to(torch.uint8).contiguous()
    if tokens.shape[1] == 1 and seq.shape[1] > 1:
        return _decode(seq, window, order, alternatives), KeyState(cache)
    size = seq.shape[1]
    start = size - tokens.shape[1]
    pos = torch.arange(size, device=seq.device)
    indices = pos.expand(batch, -1)
    packed = torch.zeros_like(seq)
    found = torch.zeros_like(tokens)
    length = torch.zeros_like(tokens)
    count = torch.zeros_like(tokens)
    records = []
    for n in range(1, min(order, size) + 1):
        packed = (F.pad(packed[:, :-1], (1, 0)) << 8) | seq
        keys = packed.masked_fill(pos < n - 1, -1)
        sorted_keys, permutation = keys.sort(dim=1, stable=True)
        previous = F.pad(permutation[:, :-1], (1, 0), value=-1)
        same = sorted_keys.eq(F.pad(sorted_keys[:, :-1], (1, 0), value=-2))
        same = same & sorted_keys.ge(0) & (permutation - previous <= window)
        # Count at most two earlier matches within the distance limit.
        twice = (same & F.pad(same[:, :-1], (1, 0))
                 & (permutation - F.pad(previous[:, :-1], (1, 0), value=-1) <= window))
        prior = torch.zeros_like(seq).scatter_(1, permutation, torch.where(same, previous, -1))
        prior = prior[:, start:]
        hit = prior >= 0
        found = torch.where(hit, prior, found)
        length = torch.where(hit, n, length)
        repeated = torch.zeros_like(same).scatter_(1, permutation, twice)[:, start:]
        count = torch.where(hit, 1 + repeated.long(), count)
        if alternatives:
            third = same & F.pad(same[:, :-1], (1, 0)) & F.pad(same[:, :-2], (2, 0))[:, :size]
            third = third & (permutation - F.pad(previous[:, :-2], (2, 0))[:, :size] <= window)
            frequent = torch.zeros_like(same).scatter_(1, permutation, third)[:, start:]
            candidate = seq.gather(1, (prior + 1).clamp_max(size - 1))
            records.append(torch.stack((candidate.masked_fill(~hit, 0),
                            torch.where(hit, indices[:, start:] - prior, 0),
                            hit.long() + repeated.long() + frequent.long()), -1))
    distance = torch.where(length > 0, indices[:, start:] - found, 0)
    value = seq.gather(1, (found + 1).clamp_max(size - 1)).masked_fill(length == 0, 0)
    candidates = None
    if alternatives:
        records.extend([torch.zeros_like(records[0])] * (order - len(records)))
        candidates = torch.stack(records, -2)
    return Match(value, length, distance, count, candidates), KeyState(cache)


class CopyPolicy(nn.Module):
    """Score a suffix match without per-byte key or value parameters."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(13, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.constant_(self.network[-1].bias, -4.0)

    @staticmethod
    def features(logits: torch.Tensor, match: Match):
        # Detach calibration statistics so the backbone never learns to
        # distort its own confidence to manipulate the copy decision.
        lp = logits.detach().float().log_softmax(-1)
        chosen = lp.gather(-1, match.value.unsqueeze(-1)).squeeze(-1)
        peak = lp.amax(-1)
        entropy = -(lp.exp() * lp).sum(-1)
        return torch.cat((
            F.one_hot(match.length, num_classes=7).float(),
            torch.stack((chosen.clamp_min(-30) / 10, peak / 5, entropy / 5,
                         (match.previous_count == 2).float(), match.distance.float().log1p() / 8,
                         (chosen == peak).float()), -1),
        ), -1)

    def forward(self, logits: torch.Tensor, match: Match):
        gate = self.network(self.features(logits, match)).squeeze(-1)
        return mix_copy(logits, match, gate)


def mix_copy(logits: torch.Tensor, match: Match, gate: torch.Tensor):
    """Mix the neural distribution with an exact point mass on the successor."""
    lp = logits.float().log_softmax(-1)
    idx = match.value.unsqueeze(-1)
    base = lp + F.logsigmoid(-gate).unsqueeze(-1)
    copied = torch.logaddexp(base.gather(-1, idx), F.logsigmoid(gate).unsqueeze(-1))
    return torch.where(match.length.unsqueeze(-1) > 0, base.scatter(-1, idx, copied), lp)


class SuffixPolicy(nn.Module):
    """Learn which match length, if any, predicts the successor."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(6 * 6 + 2, 64), nn.SiLU(), nn.Linear(64, 6))
        nn.init.constant_(self.network[-1].bias, -4)

    @staticmethod
    def features(logits, match):
        values, distance, count = match.alternatives.unbind(-1)
        lp = logits.detach().float().log_softmax(-1)
        score = lp.gather(-1, values)
        peak = lp.amax(-1, keepdim=True)
        entropy = -(lp.exp() * lp).sum(-1, keepdim=True)
        return torch.cat((peak / 5, entropy / 5, score.clamp_min(-30) / 10,
                          distance.float().log1p() / 8, (count == 1).float(),
                          (count == 2).float(), (count >= 3).float(), (score == peak).float()), -1)

    def weights(self, features):
        available = features[..., 8:14] > 0
        scores = self.network(features).masked_fill(~available, -torch.inf)
        return F.pad(scores, (1, 0), value=0).log_softmax(-1)

    def forward(self, logits, match):
        weights = self.weights(self.features(logits, match))
        base = logits.float().log_softmax(-1) + weights[..., :1]
        extra = torch.zeros_like(base).scatter_add(-1, match.alternatives[..., 0],
                                                   weights[..., 1:].exp())
        return torch.logaddexp(base, extra.clamp_min(1e-38).log().masked_fill(extra == 0, -torch.inf))


class DynamicDeltaLM(nn.Module):
    """One model, one decision rule for ordinary text and delayed queries."""

    def __init__(self, backbone: nn.Module, *, window: int = 4096, order: int = 6,
                 select_length: bool = False):
        super().__init__()
        if backbone.config.vocab_size != 256:
            raise ValueError("dynamic byte memory requires a 256-byte vocabulary")
        if not 1 <= order <= 6:
            raise ValueError("policy supports orders 1..6")
        self.backbone = backbone
        if select_length and order != 6:
            raise ValueError("length selection requires all six orders")
        self.select_length = select_length
        self.policy = SuffixPolicy() if select_length else CopyPolicy()
        self.window = window
        self.order = order

    def forward(self, tokens, states=None):
        if states is not None and len(states) != len(self.backbone.blocks) + 1:
            raise ValueError("expected backbone layers followed by one byte history")
        result = self.backbone(tokens, None if states is None else states[:-1])
        match, cache = discover(tokens, None if states is None else states[-1],
                                window=self.window, order=self.order, alternatives=self.select_length)
        return {"logits": self.policy(result["logits"], match),
                "states": result["states"] + [cache], "match": match}

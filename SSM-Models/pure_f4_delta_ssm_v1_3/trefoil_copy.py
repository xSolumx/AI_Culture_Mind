"""Optional single-stream Triton implementation of six-order suffix selection."""

import torch
import triton
import triton.language as tl


@triton.jit
def _find(History, Token, Records):
    # Distance d maps current token to History[4101 - d]. A negative
    # sentinel makes a missing prefix ineligible even when padding repeats.
    order = tl.program_id(0)
    d = tl.arange(0, 4096) + 1
    valid = tl.load(History + 4101 - d) == tl.load(Token).to(tl.int32)
    for i in tl.static_range(1, 6):
        if order >= i:
            byte = tl.load(History + 4101 - i)
            valid = valid & (byte >= 0) & (tl.load(History + 4101 - d - i) == byte)
    total = tl.sum(valid.to(tl.int32), axis=0)
    last = tl.min(tl.where(valid, d, 4097), axis=0)
    candidate = tl.load(History + 4102 - last, mask=(last > 1) & (last <= 4096), other=0)
    tl.store(Records + order, tl.where(last == 1, tl.load(Token).to(tl.int32), candidate))
    tl.store(Records + order + 6, tl.where(total > 0, last, 0))
    tl.store(Records + order + 12, tl.minimum(total, 3))


@triton.jit
def _features(Logits, Records, Features, LP):
    j = tl.arange(0, 256)
    x = tl.load(Logits + j)
    peak = tl.max(x, axis=0)
    lse = tl.log(tl.sum(tl.exp(x - peak), axis=0))
    lp = x - peak - lse
    tl.store(LP + j, lp)
    entropy = -tl.sum(tl.exp(lp) * lp, axis=0)
    tl.store(Features, -lse / 5.)
    tl.store(Features + 1, entropy / 5.)
    r = tl.arange(0, 8)
    value = tl.load(Records + r, mask=r < 6, other=0)
    distance = tl.load(Records + 6 + r, mask=r < 6, other=0)
    count = tl.load(Records + 12 + r, mask=r < 6, other=0)
    score = tl.load(Logits + value)
    tl.store(Features + 2 + r, tl.maximum(score - peak - lse, -30.) / 10., mask=r < 6)
    tl.store(Features + 8 + r, tl.log(1. + distance) / 8., mask=r < 6)
    tl.store(Features + 14 + r, (count == 1).to(tl.float32), mask=r < 6)
    tl.store(Features + 20 + r, (count == 2).to(tl.float32), mask=r < 6)
    tl.store(Features + 26 + r, (count >= 3).to(tl.float32), mask=r < 6)
    tl.store(Features + 32 + r, (score == peak).to(tl.float32), mask=r < 6)


@triton.jit
def _mix(LP, Scores, Records, Out):
    r = tl.arange(0, 8)
    j = tl.arange(0, 256)
    distance = tl.load(Records + 6 + r, mask=r < 6, other=0)
    score = tl.load(Scores + r, mask=distance > 0, other=-float("inf"))
    value = tl.load(Records + r, mask=r < 6, other=-1)
    mx = tl.maximum(0., tl.max(score, axis=0))
    mass = tl.exp(score - mx)
    total = tl.sum(mass, axis=0) + tl.exp(-mx)
    copied = tl.sum(tl.where(j[:, None] == value[None, :], mass[None, :], 0.), axis=1)
    log_base = tl.load(LP + j) - mx
    log_copy = tl.log(copied)
    scale = tl.maximum(log_base, log_copy)
    tl.store(Out + j, scale + tl.log(tl.exp(log_base - scale) + tl.exp(log_copy - scale)) - tl.log(total))


class CopyStep:
    def __init__(self, policy, prefix):
        if len(prefix) != 1 or policy.training:
            raise ValueError("single stream and frozen policy required")
        self.policy = policy
        self.history = torch.full((4101,), -1, device=prefix.device, dtype=torch.int32)
        self.history[-min(prefix.shape[1], 4101):].copy_(prefix[0, -4101:])

    def __call__(self, token, logits):
        records = self.history.new_empty(18)
        features = logits.new_empty(1, 38)
        lp = torch.empty_like(logits)
        out = torch.empty_like(logits)
        _find[(6,)](self.history, token, records, num_warps=8)
        _features[(1,)](logits, records, features, lp, num_warps=1)
        scores = self.policy.network(features)
        _mix[(1,)](lp, scores, records, out)
        self.history.copy_(torch.cat((self.history[1:], token[0].int())))
        return out

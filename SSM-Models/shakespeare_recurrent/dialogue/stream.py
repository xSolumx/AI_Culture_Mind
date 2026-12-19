"""SM75 batch-one cache. A key becomes readable only when its successor arrives."""

import torch
import triton
import triton.language as tl
from torch.nn import functional as F

from .memory import WINDOW, capture


@triton.jit
def _write(
    Position,
    Token,
    Projected,
    Prev,
    Raw,
    RawPrev,
    PointerPrev,
    K,
    EK,
    Values,
    Write,
    Errors,
    Params,
    Q,
    SIGNED: tl.constexpr,
):
    t = tl.load(Position) - 1
    slot = (t - 1) % 4096
    j = tl.arange(0, 256)
    x = tl.load(Raw + j)
    b = tl.load(Token)
    m = tl.max(x, axis=0)
    tl.store(RawPrev + j, x - m - tl.log(tl.sum(tl.exp(x - m), axis=0)))
    if SIGNED:
        prob = tl.exp(tl.load(PointerPrev + j))
        tl.store(Errors + slot * 256 + j, (b == j).to(tl.float32) - prob)
    p = tl.arange(0, 32)
    for head in tl.static_range(0, 2 if SIGNED else 1):
        offset = 34 * head
        k = tl.load(Prev + offset + p)
        q = tl.load(Projected + offset + p)
        k = k * tl.rsqrt(tl.maximum(tl.sum(k * k, axis=0), 1.0e-24))
        q = q * tl.rsqrt(tl.maximum(tl.sum(q * q, axis=0), 1.0e-24))
        if head == 0:
            tl.store(K + slot * 32 + p, k)
        else:
            tl.store(EK + slot * 32 + p, k)
        tl.store(Q + 32 * head + p, q)
    tl.store(Values + slot, b)


@triton.jit
def _commit(Position, Token, Prev, RawPrev, Params, Write):
    slot = (tl.load(Position) - 2) % 4096
    surprise = tl.minimum(-tl.load(RawPrev + tl.load(Token)), 10.0)
    obs = tl.load(Params + 2) * surprise + tl.load(Prev + 33)
    tl.store(Write + slot, obs)


@triton.jit
def _scores(
    Position,
    K,
    EK,
    Values,
    Write,
    Params,
    EP,
    Q,
    Exact,
    Score,
    Weight,
    SIGNED: tl.constexpr,
):
    r = tl.program_id(0) * 64 + tl.arange(0, 64)
    j = tl.arange(0, 32)
    t = tl.load(Position) - 1
    d = (t - 1 - r + 4096) % 4096 + 1
    valid = d <= t
    offsets = r[:, None] * 32 + j[None, :]
    key = tl.load(K + offsets)
    q = tl.load(Q + j)
    sim = tl.sum(key * q[None, :], axis=1)
    b = tl.load(Values + r)
    lp = tl.maximum(tl.load(Exact + b), -15.0)
    ld = tl.log(d.to(tl.float32))
    score = (
        tl.load(Params) * sim
        + tl.load(Write + r)
        - tl.load(Params + 1) * ld
        + tl.load(Params + 3) * lp
    )
    tl.store(Score + r, tl.where(valid, score, -float("inf")))
    if SIGNED:
        key2 = tl.load(EK + offsets)
        q2 = tl.load(Q + 32 + j)
        sim2 = tl.sum(key2 * q2[None, :], axis=1)
        w = tl.load(EP) * (sim2 - 1) - tl.load(EP + 1) * ld + tl.load(EP + 2)
        tl.store(Weight + r, tl.where(valid, tl.exp(w), 0.0))


@triton.jit
def _combine(Score, Values, Projected, Params, Exact, Out):
    j = tl.arange(0, 4096)
    s = tl.load(Score + j)
    prior = tl.load(Params + 4) + tl.load(Projected + 32)
    peak = tl.maximum(tl.max(s, axis=0), prior)
    mass = tl.exp(s - peak)
    keep = tl.exp(prior - peak)
    inv = 1.0 / (tl.sum(mass, axis=0) + keep)
    token = tl.load(Values + j)
    p = tl.arange(0, 256)
    tl.store(Out + p, tl.exp(tl.load(Exact + p)) * keep * inv)
    tl.debug_barrier()
    tl.atomic_add(Out + token, mass * inv, sem="relaxed")
    tl.debug_barrier()
    total = tl.load(Out + p)
    tl.store(Out + p, tl.log(tl.maximum(total, 1.0e-38)))


@triton.jit
def _correct(Out, Correction, Final):
    j = tl.arange(0, 256)
    delta = tl.load(Correction + j)
    x = tl.load(Out + j) + 4.0 * tl.extra.cuda.libdevice.tanh(0.25 * delta)
    m = tl.max(x, axis=0)
    tl.store(Final + j, x - m - tl.log(tl.sum(tl.exp(x - m), axis=0)))


class Retrieval:
    capture = staticmethod(capture)

    def __init__(self, key, error=None):
        self.key = key
        self.error = error
        weights = [key.project.weight, key.control.weight]
        biases = [key.weights.new_zeros(32), key.control.bias]
        if error is not None:
            weights.append(error.project.weight)
            biases.append(key.weights.new_zeros(32))
        self.weights = torch.cat(weights)
        self.bias = torch.cat(biases)

    def project(self, h):
        return F.linear(h, self.weights, self.bias)

    def prefill(self, ids, h, logits, exact):
        bare = logits.log_softmax(-1)
        p = self.key.read(h, ids, bare, exact)
        z = p if self.error is None else self.error.read(h, ids, p)
        t = ids.shape[1]
        first = max(t - 1 - WINDOW, 0)
        src = slice(first, t - 1)
        slots = torch.arange(first, t - 1, device=ids.device) % WINDOW
        self.prev = self.project(h[:, -1:]).clone()
        self.rawprev = bare[:, -1:].clone()
        self.pointer = p[:, -1:].clone()
        self.k = h.new_zeros(WINDOW, 32)
        self.write = h.new_zeros(WINDOW)
        self.values = ids.new_zeros(WINDOW, dtype=torch.int32)
        dest = ids[0, first + 1 :]
        self.values[slots] = dest.int()
        k, c = self.key.features(h)
        self.k[slots] = k[0, src]
        surprise = -bare[0, src].gather(1, dest[:, None]).squeeze(1)
        self.write[slots] = c[0, src, 1] + self.key.weights[2] * surprise.clamp(
            max=10.0
        )
        self.tensors = [
            self.prev,
            self.rawprev,
            self.pointer,
            self.k,
            self.write,
            self.values,
        ]
        self.ek, self.errors = self.k, self.k
        if self.error is not None:
            self.ek = h.new_zeros(WINDOW, 32)
            self.ek[slots] = self.error.keys(h)[0, src]
            self.errors = h.new_zeros(WINDOW, 256)
            residual = -p[0, src].exp()
            residual.scatter_add_(1, dest[:, None], torch.ones_like(residual[:, :1]))
            self.errors[slots] = residual
            self.tensors.extend([self.ek, self.errors])
        return z[:, -1:].clone()

    def __call__(self, token, pos, proj, raw, exact):
        signed = self.error is not None
        q = raw.new_empty(64)
        s = raw.new_empty(WINDOW)
        w = raw.new_empty(WINDOW)
        params = self.key.weights
        ep = self.error.weights if signed else params
        _commit[(1,)](
            pos, token, self.prev, self.rawprev, params, self.write, num_warps=1
        )
        _write[(1,)](
            pos,
            token,
            proj,
            self.prev,
            raw,
            self.rawprev,
            self.pointer,
            self.k,
            self.ek,
            self.values,
            self.write,
            self.errors,
            params,
            q,
            signed,
            num_warps=4,
        )
        _scores[(64,)](
            pos,
            self.k,
            self.ek,
            self.values,
            self.write,
            params,
            ep,
            q,
            exact,
            s,
            w,
            signed,
        )
        self.prev.copy_(proj)
        _combine[(1,)](s, self.values, proj, params, exact, self.pointer, num_warps=8)
        if not signed:
            return self.pointer
        out = torch.empty_like(exact)
        _correct[(1,)](self.pointer, w @ self.errors, out, num_warps=4)
        return out

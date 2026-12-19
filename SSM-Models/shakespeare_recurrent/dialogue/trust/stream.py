"""One extra CUDA graph kernel for adapting the final readout on SM75."""

import torch
import triton
import triton.language as tl

from ..stream import Retrieval
from .gate import predict


@triton.jit
def _gate(B, P, E, W, Out):
    j = tl.arange(0, 256)
    b = tl.load(B + j)
    p = tl.load(P + j)
    e = tl.load(E + j)
    u = tl.exp(b)
    v = tl.exp(p)
    z = tl.exp(e)
    ub = tl.max(u, 0)
    hb = -tl.sum(b * u, 0)
    up = tl.max(v, 0)
    hp = -tl.sum(p * v, 0)
    ue = tl.max(z, 0)
    he = -tl.sum(e * z, 0)
    dp = 0.5 * tl.sum(tl.abs(v - u), 0)
    de = 0.5 * tl.sum(tl.abs(z - v), 0)
    # Only the first intercept is fitted for inverse temperature.
    result = 2.0 * tl.sigmoid(tl.load(W)) * b
    for row in tl.static_range(1, 3):
        w = W + 9 * row
        a = tl.load(w) + tl.load(w + 1) * ub + tl.load(w + 2) * hb
        a += tl.load(w + 3) * up + tl.load(w + 4) * hp
        a += tl.load(w + 5) * ue + tl.load(w + 6) * he
        a += tl.load(w + 7) * dp + tl.load(w + 8) * de
        if row == 1:
            result += 2.0 * tl.sigmoid(a) * (p - b)
        else:
            result += 2.0 * tl.sigmoid(a) * (e - p)
    peak = tl.max(result, 0)
    tl.store(Out + j, result - peak - tl.log(tl.sum(tl.exp(result - peak), 0)))


class TrustRetrieval(Retrieval):
    def __init__(self, key, error, gate):
        super().__init__(key, error)
        if (
            gate.shape != (3, 9)
            or gate.dtype != torch.float32
            or not gate.is_cuda
            or gate[0, 1:].any()
            or not gate.isfinite().all()
        ):
            raise ValueError("expected gate with scalar inverse temperature on CUDA")
        self.gate = gate.contiguous()

    def prefill(self, ids, h, logits, exact):
        final = super().prefill(ids, h, logits, exact)
        return predict(self.rawprev, self.pointer, final, self.gate)

    def __call__(self, token, pos, proj, raw, exact):
        final = super().__call__(token, pos, proj, raw, exact)
        out = torch.empty_like(final)
        _gate[(1,)](self.rawprev, self.pointer, final, self.gate, out, num_warps=4)
        return out

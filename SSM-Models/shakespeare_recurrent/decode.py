"""FP32 batch-one inference on Turing. Fixed-size state, single graph per stream."""

import torch
import triton
import triton.language as tl
from pure_f4_delta_ssm_v1_3.trefoil_fast import _attend, _residual, _swiglu
from torch.nn import functional as F


@triton.jit
def _cell(Input, Token, Gates, Hidden, Cell, Scale, Normalized, FIRST: tl.constexpr):
    j = tl.arange(0, 256)
    row = tl.load(Token) * 768 if FIRST else 0
    mask = j < 192
    i = tl.load(Gates + j, mask, 0.0) + tl.load(Input + row + j, mask, 0.0)
    f = tl.load(Gates + 192 + j, mask, 0.0) + tl.load(Input + row + 192 + j, mask, 0.0)
    g = tl.load(Gates + 384 + j, mask, 0.0) + tl.load(Input + row + 384 + j, mask, 0.0)
    o = tl.load(Gates + 576 + j, mask, 0.0) + tl.load(Input + row + 576 + j, mask, 0.0)
    c = tl.sigmoid(f) * tl.load(Cell + j, mask, 0.0) + tl.sigmoid(
        i
    ) * tl.extra.cuda.libdevice.tanh(g)
    h = tl.sigmoid(o) * tl.extra.cuda.libdevice.tanh(c)
    tl.store(Cell + j, c, mask)
    tl.store(Hidden + j, h, mask)
    if FIRST:
        inv = tl.rsqrt(tl.sum(h * h, axis=0) / 192 + 1.1920928955078125e-7)
        gain = tl.load(Scale + j, mask, 0.0)
        tl.store(Normalized + j, h * inv * gain, mask)


class Stream:
    """Capture after prefill. The logits buffer is overwritten on each replay."""

    def __init__(self, m, prefix, policy=None, *, retrieval=None):
        if (
            m.training
            or not torch.is_inference_mode_enabled()
            or not m.attention
            or prefix.ndim != 2
            or prefix.size(0) != 1
            or prefix.size(1) < 128
            or prefix.dtype != torch.long
            or not prefix.is_cuda
            or m.embedding.weight.dtype != torch.float32
            or torch.cuda.get_device_capability(prefix.device) != (7, 5)
        ):
            raise ValueError(
                "need one SM75 FP32 stream in eval and inference mode with at least 128 bytes"
            )
        self.model = m
        self.retrieval = retrieval
        if retrieval is None:
            out = m(prefix, cache=True)
        else:
            if policy is None:
                raise ValueError(
                    "the retrieval readout requires the frozen suffix policy"
                )
            with retrieval.capture(m) as features:
                out = m(prefix, cache=True)
        self.initial = out["logits"][:, -1:].clone()
        self.token = prefix[:, -1:].clone()
        self.h1, self.c1, self.h2, self.c2, k, v = out["state"]
        self.k, self.v = (z.roll(prefix.size(1) % 128, 2).contiguous() for z in (k, v))
        self.pos = torch.tensor(prefix.size(1), device=prefix.device)
        self.tensors = [self.h1, self.c1, self.h2, self.c2, self.k, self.v, self.pos]
        self.table = F.linear(
            m.enter(m.embedding.weight),
            m.first.weight_ih_l0,
            m.first.bias_ih_l0 + m.first.bias_hh_l0,
        )
        self.bias = m.second.bias_ih_l0 + m.second.bias_hh_l0
        self.copy_step = None
        if policy is not None:
            from pure_f4_delta_ssm_v1_3.dynamic_keys import discover
            from pure_f4_delta_ssm_v1_3.trefoil_copy import CopyStep

            self.copy_step = CopyStep(policy, prefix)
            self.tensors.append(self.copy_step.history)
            match = discover(prefix, alternatives=True)[0]
            exact = policy(out["logits"], match)
            self.initial = exact[:, -1:].clone()
            if retrieval is not None:
                self.initial = retrieval.prefill(
                    prefix, features[0], out["logits"], exact
                )
                self.tensors.extend(retrieval.tensors)
        snapshot = [t.clone() for t in self.tensors]
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(4):
                self._step()
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=side):
            self.logits = self._step()
        for t, old in zip(self.tensors, snapshot, strict=True):
            t.copy_(old)

    def _step(self):
        m = self.model
        z = torch.empty_like(self.h1)
        _cell[(1,)](
            self.table,
            self.token,
            F.linear(self.h1, m.first.weight_hh_l0),
            self.h1,
            self.c1,
            m.middle.weight,
            z,
            True,
            num_warps=1,
        )
        _cell[(1,)](
            F.linear(z, m.second.weight_ih_l0, self.bias),
            self.token,
            F.linear(self.h2, m.second.weight_hh_l0),
            self.h2,
            self.c2,
            m.middle.weight,
            z,
            False,
            num_warps=1,
        )
        x, a = torch.empty_like(z), torch.empty_like(z)
        _residual[(1,)](
            self.h1, self.h2, z, m.norm.weight, x, z, False, 192, 256, num_warps=1
        )
        if self.retrieval is not None:
            projected = self.retrieval.project(z)
        _attend[(6,)](m.qkv(z), self.k, self.v, m.freq, self.pos, a, 6, 3, 32, 128, 32)
        r = torch.empty_like(z)
        _residual[(1,)](
            x, m.proj(a), z, m.ff.weight, r, z, False, 192, 256, num_warps=1
        )
        act = z.new_empty(1, 1, 200)
        _swiglu[(2,)](m.up(z), act, 200, 128, num_warps=1)
        _residual[(1,)](
            r, m.down(act), z, m.final.weight, x, z, False, 192, 256, num_warps=1
        )
        self.pos.add_(1)
        scores = F.linear(z, m.embedding.weight)
        if self.copy_step is None:
            return scores
        exact = self.copy_step(self.token, scores)
        if self.retrieval is not None:
            return self.retrieval(self.token, self.pos, projected, scores, exact)
        return exact

    def step(self, token):
        if (
            token.shape != self.token.shape
            or token.dtype != torch.long
            or token.device != self.token.device
        ):
            raise ValueError("one device-resident byte ID required")
        self.token.copy_(token)
        self.graph.replay()
        return self.logits

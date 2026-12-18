"""SM75 incremental decoding for Trefoil and upstream Mamba-3 SISO."""

import torch
from torch.nn import functional as F

from .trefoil import OfficialSISO, Trefoil


def step3(model, token, states):
    from mamba_ssm.ops.triton.mamba3.mamba3_siso_step import mamba3_siso_step
    x = model.embedding(token[:, 0])
    for layer, norm, cache in zip(model.layers, model.norms, states, strict=True):
        d, h = layer.d_inner, layer.nheads
        z, v, b, c, dt, a, trap, angles = layer.in_proj(norm(x)).split(
            [d, d, layer.d_state, layer.d_state, h, h, h, layer.num_rope_angles], -1)
        dt, b, c, v, z, _, a, angles = layer._preprocess(a, dt, b, c, v, z, trap, angles)
        y, nxt = mamba3_siso_step(
            Q=c[:, 0], K=b[:, 0], V=v, ADT=a*dt, DT=dt, Trap=trap,
            Q_bias=layer.C_bias[:, 0], K_bias=layer.B_bias[:, 0], Angles=angles,
            D=layer.D, Z=None if layer.is_outproj_norm else z, Input_States=cache)
        for dest, value in zip(cache, nxt, strict=True):
            dest.copy_(value)
        y = y.flatten(1)
        if layer.is_outproj_norm:
            y = layer.norm(y, z.flatten(1))
        x = x + layer.out_proj(y)
    return F.linear(model.final(x), model.embedding.weight)[:, None]


def prefill(model, prefix, passes=None):
    if isinstance(model, Trefoil):
        out = model(prefix, passes=passes, cache=True)
        states, prev, pos = out["state"]
        return out["logits"], out["state"], [t for pair in states for t in pair] + [prev, pos]
    if not isinstance(model, OfficialSISO) or passes is not None:
        raise ValueError("expected upstream SISO without early exits")
    from mamba_ssm.utils.generation import InferenceParams
    params = InferenceParams(max_seqlen=prefix.shape[1] + 1, max_batch_size=len(prefix))
    logits = model(prefix, inference_params=params)["logits"]
    states = [(a, b, c.squeeze(1), d) for a, b, c, d in params.key_value_memory_dict.values()]
    return logits, states, [t for group in states for t in group]


class Decoder:
    """Captures a single step with fixed addresses. Output is overwritten on replay."""

    def __init__(self, model, prefix, passes=None, *, fused=False, policy=None):
        if (model.training or not torch.is_inference_mode_enabled() or not prefix.is_cuda
                or prefix.ndim != 2 or prefix.dtype != torch.long or prefix.size(1) < 1
                or torch.cuda.get_device_capability(prefix.device) != (7, 5)):
            raise ValueError("use an SM75 int64 batch in inference_mode with eval weights")
        if isinstance(model, Trefoil) and prefix.shape[1] < model.cfg.window:
            raise ValueError("fill the attention window before capture")
        self.model = model
        self.token = prefix[:, -1:].clone()
        logits, self.state, self.tensors = prefill(model, prefix, passes)
        self.fast = None
        if fused:
            if not isinstance(model, Trefoil):
                raise ValueError("fused kernels require Trefoil")
            from .trefoil_fast import FastStep
            self.fast = FastStep(model, prefix, self.state)
            self.tensors = self.fast.tensors
            self.state = None
        self.initial = logits[:, -1:].clone()
        self.copy_step = None
        if policy is not None:
            from .dynamic_keys import discover
            from .trefoil_copy import CopyStep
            self.copy_step = CopyStep(policy, prefix)
            self.tensors.append(self.copy_step.history)
            self.initial = policy(logits, discover(prefix, alternatives=True)[0])[:, -1:].clone()
        snapshot = [t.clone() for t in self.tensors]
        side = torch.cuda.Stream(device=prefix.device)
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(4):
                self._step()
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=side):
            self.logits = self._step()
        for tensor, saved in zip(self.tensors, snapshot, strict=True):
            tensor.copy_(saved)

    def _step(self):
        if self.fast is not None:
            logits = self.fast(self.token)
        elif isinstance(self.model, Trefoil):
            logits = self.model.step(self.token, self.state)
        else:
            logits = step3(self.model, self.token, self.state)
        return logits if self.copy_step is None else self.copy_step(self.token, logits)

    def step(self, token):
        if token.shape != self.token.shape or token.device != self.token.device or token.dtype != torch.long:
            raise ValueError("expected one CUDA byte ID per stream")
        self.token.copy_(token)
        self.graph.replay()
        return self.logits

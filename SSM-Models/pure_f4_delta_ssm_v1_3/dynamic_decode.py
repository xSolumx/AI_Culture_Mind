"""Fixed-shape SM75 graph replay for the selected Delta and Mamba-2 checkpoints."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from .benchmark_sparse_inference_cost import _cache_tensors
from .benchmark_train import _file_sha256
from .data import tiny_shakespeare_bytes
from .dynamic_confirm import read_checked
from .dynamic_keys import SuffixPolicy, discover
from .dynamic_train import FRESH, MAMBA, build
from .lean_quality import SEEDS, environment, revision, write_json


class GraphDecoder:
    """Single-stream fixed-shape inference. Each step returns borrowed logits.

    Use a full history window at construction so graph inputs never resize.
    A new instance starts a new stream. The optional policy selects the
    official Mamba-2 cache adapter. Call inside torch.inference_mode().
    """

    def __init__(self, model, prefix, policy=None):
        if not torch.is_inference_mode_enabled() or model.training:
            raise ValueError("use inference_mode and an evaluation model")
        if (not prefix.is_cuda or prefix.dtype != torch.long
                or torch.cuda.get_device_capability(prefix.device) != (7, 5)):
            raise ValueError("expected SM75 CUDA int64 prefix")
        limit = model.window + model.order - 1 if policy is None else 4101
        if prefix.ndim != 2 or prefix.shape[1] < limit:
            raise ValueError("graph replay requires a filled byte history")
        self.model, self.policy = model, policy
        self.token = prefix[:, -1:].clone()
        if policy is None:
            self.state = model(prefix)["states"]
            self.tensors = list(_cache_tensors(self.state[:-1], None)) + [self.state[-1].history]
        else:
            from mamba_ssm.utils.generation import InferenceParams

            self.params = InferenceParams(max_seqlen=prefix.shape[1] + 1,
                                          max_batch_size=prefix.shape[0])
            model(prefix, inference_params=self.params)
            self.params.seqlen_offset = prefix.shape[1]
            self.history = discover(prefix, alternatives=True)[1]
            self.tensors = list(_cache_tensors(None, self.params)) + [self.history.history]
        # The native Mamba-2 step updates its fixed SSM/conv cache in place.
        # Its offset only selects the decode path, no absolute positions.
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
        if self.policy is None:
            out = self.model(self.token, self.state)
            next_state = out["states"]
            source = list(_cache_tensors(next_state[:-1], None)) + [next_state[-1].history]
            for dst, src in zip(self.tensors, source, strict=True):
                dst.copy_(src)
            return out["logits"]
        out = self.model(self.token, inference_params=self.params)
        match, cache = discover(self.token, self.history, alternatives=True)
        self.history.history.copy_(cache.history)
        return self.policy(out["logits"], match)

    def step(self, token):
        if token.shape != self.token.shape or token.device != self.token.device or token.dtype != torch.long:
            raise ValueError("expected one CUDA byte ID per stream")
        self.token.copy_(token)
        self.graph.replay()
        return self.logits


@torch.inference_mode()
def measure(model, tokens, policy=None):
    if policy is None:
        reference = model(tokens)["logits"]
    else:
        reference = policy(model(tokens)["logits"], discover(tokens, alternatives=True)[0])
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated()
    start = time.perf_counter()
    decoder = GraphDecoder(model, tokens[:, :4128], policy)
    torch.cuda.synchronize()
    setup = time.perf_counter() - start
    retained = torch.cuda.memory_allocated() - allocated
    # Cloning is necessary for parity testing because output storage is reused.
    actual = torch.cat([decoder.step(t).clone() for t in tokens[:, 4128:].split(1, 1)], 1)
    expected = reference[:, 4128:]
    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4)
    samples = []
    inputs = tokens[:, 4128:].split(1, 1)
    for _ in range(5):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for x in inputs:
            decoder.step(x)
        torch.cuda.synchronize()
        samples.append(1000 * (time.perf_counter() - start) / len(inputs))
    return dict(setup_seconds=setup, samples_ms=samples, median_ms=statistics.median(samples),
                extra_allocated_bytes=retained, max_log_error=float((actual - expected).abs().max()),
                top_changes=int((actual.argmax(-1) != expected.argmax(-1)).sum()))


def run(root, output):
    start, env = revision(), environment()
    valid, sha = tiny_shakespeare_bytes("validation", offline=True)
    x = valid[:4384][None].cuda()
    results = {}
    for group, seed in (("selector", SEEDS[0]), ("deep", FRESH[0])):
        report = json.loads((root / group / "dynamic.json").read_text())
        model = read_checked(root / group, seed, report)
        results[group] = measure(model, x)
        print(group, results[group], flush=True)
    seed = FRESH[0]
    path = root / "harmonic" / f"{MAMBA}_{seed}.pt"
    control = root / "final" / f"mamba_policy_{seed}.pt"
    paired = json.loads((root / "harmonic/paired.json").read_text())
    confirmed = json.loads((root / "final/confirmation.json").read_text())
    if (_file_sha256(path) != paired["results"][0][MAMBA]["checkpoint_sha256"]
            or _file_sha256(control) != confirmed["results"][0]["control_sha256"]):
        raise ValueError("baseline digest drift")
    model = build(MAMBA, seed).cuda().eval()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state_dict"])
    policy = SuffixPolicy().cuda().eval()
    policy.load_state_dict(torch.load(control, map_location="cpu", weights_only=True))
    results[MAMBA] = measure(model, x, policy)
    print(MAMBA, results[MAMBA], flush=True)
    if start != revision():
        raise RuntimeError("checkout drift")
    write_json(output, dict(results=results, revision=start, environment=env, validation_sha256=sha))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.root, args.output)

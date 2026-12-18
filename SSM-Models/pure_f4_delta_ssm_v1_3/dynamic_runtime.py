"""SM75 batch-one latency, backing storage and output parity of trained models."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from .benchmark_sparse_inference_cost import _cache_sizes, _cache_tensors
from .benchmark_train import _file_sha256
from .data import tiny_shakespeare_bytes
from .dynamic_confirm import read_checked
from .dynamic_keys import SuffixPolicy, discover
from .dynamic_train import FRESH, MAMBA, build
from .lean_quality import SEEDS, environment, revision, write_json


@torch.inference_mode()
def measure(model, tokens, *, policy=None):
    from mamba_ssm.utils.generation import InferenceParams

    def step(x, state):
        if policy is None:
            out = model(x, state)
            return out["logits"], out["states"]
        params, cache = (InferenceParams(max_seqlen=4200, max_batch_size=1), None) if state is None else state
        logits = model(x, inference_params=params)["logits"]
        params.seqlen_offset += x.shape[1]
        match, cache = discover(x, cache, alternatives=True)
        return policy(logits, match), (params, cache)

    def measure_once():
        torch.cuda.synchronize()
        start = time.perf_counter()
        prefill, state = step(tokens[:, :4096], None)
        torch.cuda.synchronize()
        elapsed = 1000 * (time.perf_counter() - start)
        parts = [prefill]
        for t in range(4096, 4112):
            answer, state = step(tokens[:, t:t + 1], state)
            parts.append(answer)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for t in range(4112, 4176):
            answer, state = step(tokens[:, t:t + 1], state)
            parts.append(answer)
        torch.cuda.synchronize()
        ms = 1000 * (time.perf_counter() - start) / 64
        if policy is not None:
            tensors = list(_cache_tensors(None, state[0])) + [state[1].history]
        else:
            tensors = list(_cache_tensors(state[:-1], None)) + [state[-1].history]
        logical, retained = _cache_sizes(tensors)
        return torch.cat(parts, 1), dict(prefill_ms=elapsed, decode_ms=ms,
                                        logical_bytes=logical, retained_bytes=retained)

    actual, _ = measure_once()
    if policy is None:
        expected = model(tokens)["logits"]
    else:
        expected = policy(model(tokens)["logits"], discover(tokens, alternatives=True)[0])
    changes = int((actual.argmax(-1) != expected.argmax(-1)).sum())
    error = float((actual - expected).abs().max())
    runs = [measure_once()[1] for _ in range(3)]
    return dict(max_log_error=error, changed_top_bytes=changes, samples=runs,
                prefill_ms=statistics.median(r["prefill_ms"] for r in runs),
                decode_ms=statistics.median(r["decode_ms"] for r in runs))


def run(root, output):
    start, env = revision(), environment()
    valid, sha = tiny_shakespeare_bytes("validation", offline=True)
    x = valid[:4176][None].cuda()
    seed = FRESH[0]
    paired = json.loads((root / "harmonic/paired.json").read_text())
    confirmed = json.loads((root / "final/confirmation.json").read_text())
    rows = {}
    for group, item in (("selector", SEEDS[0]), ("deep", seed)):
        report = json.loads((root / group / "dynamic.json").read_text())
        model = read_checked(root / group, item, report)
        rows[group] = measure(model, x)
        print(group, rows[group], flush=True)
    mamba = build(MAMBA, seed).cuda().eval()
    path = root / "harmonic" / f"{MAMBA}_{seed}.pt"
    policy_path = root / "final" / f"mamba_policy_{seed}.pt"
    if (_file_sha256(path) != paired["results"][0][MAMBA]["checkpoint_sha256"]
            or _file_sha256(policy_path) != confirmed["results"][0]["control_sha256"]):
        raise ValueError("control weights differ")
    mamba.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state_dict"])
    policy = SuffixPolicy().cuda().eval()
    policy.load_state_dict(torch.load(policy_path, map_location="cpu", weights_only=True))
    rows[MAMBA] = measure(mamba, x, policy=policy)
    print(MAMBA, rows[MAMBA], flush=True)
    if revision() != start:
        raise RuntimeError("revision drift")
    write_json(output, dict(results=rows, revision=start, environment=env, validation_sha256=sha))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.root, args.output)

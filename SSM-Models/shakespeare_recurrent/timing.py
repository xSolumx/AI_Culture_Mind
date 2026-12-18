"""Warm batch-one latency. Same trace, protocol and historical comparison code."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

import torch
from pure_f4_delta_ssm_v1_3.data import tiny_shakespeare_bytes
from pure_f4_delta_ssm_v1_3.dynamic_keys import discover
from pure_f4_delta_ssm_v1_3.lean_quality import environment, write_json
from pure_f4_delta_ssm_v1_3.trefoil_benchmark import elapsed, measure, size
from pure_f4_delta_ssm_v1_3.trefoil_copy import CopyStep
from torch.nn import functional as F

from .decode import Stream
from .evaluate import REFERENCES, policy_for, student
from .train import SEEDS


@torch.inference_mode()
def benchmark(model, data, policy=None):
    x = data[:257].unsqueeze(0).cuda()
    prefix, tokens = x[:, :128], x[:, 128:256].split(1, 1)
    full = model(x[:, :256])["logits"]
    if policy is not None:
        full = policy(full, discover(x[:, :256], alternatives=True)[0])
    expected = full[:, 128:]
    decoder = Stream(model, prefix, policy)
    initial = [t.clone() for t in decoder.tensors]

    def reset():
        for dest, src in zip(decoder.tensors, initial, strict=True):
            dest.copy_(src)

    def replay():
        for token in tokens:
            decoder.step(token)

    def generate():
        logits = decoder.initial
        for _ in tokens:
            logits = decoder.step(logits.argmax(-1))

    def prefill():
        logits = model(prefix, cache=True)["logits"]
        if policy is not None:
            CopyStep(policy, prefix)
            policy(logits, discover(prefix, alternatives=True)[0])

    actual = torch.cat([decoder.step(t).clone() for t in tokens], 1)
    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4)
    diff = (actual - expected).abs()
    losses = [
        float(F.cross_entropy(z[0], x[0, 129:257])) / math.log(2)
        for z in (expected, actual)
    ]
    for _ in range(4):
        prefill()
    for _ in range(2):
        reset()
        replay()
        reset()
        generate()
    result = {
        "fused": True,
        "batch": 1,
        "prefix": 128,
        "steps": 128,
        "trace_full_bpb": losses[0],
        "trace_cached_bpb": losses[1],
        "max_logit_error": float(diff.max()),
        "mean_logit_error": float(diff.mean()),
        "top_changes": int((expected.argmax(-1) != actual.argmax(-1)).sum()),
        "state_bytes": size(decoder.tensors),
        "extra_table_bytes": size([decoder.table, decoder.bias]),
    }
    samples = {"decode": [], "greedy": [], "prefill": []}
    for _ in range(9):
        reset()
        samples["decode"].append(elapsed(replay, 1) / len(tokens))
        reset()
        samples["greedy"].append(elapsed(generate, 1) / len(tokens))
        samples["prefill"].append(elapsed(prefill, 20))
    for key, values in samples.items():
        result[f"{key}_samples_ms"] = values
        result[f"median_{key}_ms"] = median(values)
    return result


def run(base, output, repeat=False):
    quality = json.loads((output / "quality.json").read_text())
    data, sha = tiny_shakespeare_bytes("validation", offline=True)
    rows = {}
    for i, seed in enumerate(SEEDS):
        names = sorted(quality["means"])
        order = names[i:] + names[:i]
        for arm in order[::-1] if repeat else order:
            model, r = student(base, output, arm, seed)
            name = f"{arm}_{seed}"
            if (
                r["checkpoint_sha256"]
                != quality["rows"][name]["training"]["checkpoint_sha256"]
                or r["validation_sha256"] != sha
            ):
                raise ValueError("different checkpoint or validation corpus")
            for copy in (True, False) if repeat else (False, True):
                policy = policy_for(base, output, arm, seed) if copy else None
                row = (
                    measure(model, data, fused=arm == "duet", policy=policy)
                    if arm in REFERENCES
                    else benchmark(model, data, policy)
                )
                row["checkpoint_sha256"] = r["checkpoint_sha256"]
                key = name + ("_copy" if copy else "")
                rows[key] = row
                print(
                    key,
                    row["median_greedy_ms"],
                    row["max_logit_error"],
                    row["top_changes"],
                    flush=True,
                )
    write_json(
        output / ("speed_repeat.json" if repeat else "speed.json"),
        {"environment": environment(), "validation_sha256": sha, "rows": rows},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--repeat",
        action="store_true",
        help="reverse model and selector order within each seed",
    )
    a = p.parse_args()
    run(a.base, a.output, a.repeat)

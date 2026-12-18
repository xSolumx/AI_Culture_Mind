"""Factorial reset experiment on exactly the same test targets at every length."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import torch
from pure_f4_delta_ssm_v1_3.data import tiny_shakespeare_bytes
from pure_f4_delta_ssm_v1_3.dynamic_keys import discover
from pure_f4_delta_ssm_v1_3.lean_quality import write_json

from .evaluate import policy_for, student
from .train import SEEDS

LENGTHS = (256, 512, 1024, 2048, 4096)


def bpb(scores, y):
    return -scores.gather(-1, y[..., None]).squeeze(-1).double().mean(1) / math.log(2)


@torch.inference_mode()
def score_context(model, policy, x, y):
    rows = {}
    short = x.reshape(-1, 256)
    zshort = torch.cat([model(b)["logits"] for b in short.split(8)]).reshape(
        len(x), 4096, 256
    )
    mshort = discover(short, alternatives=True)[0]
    for length in LENGTHS:
        inputs = x.reshape(-1, length)
        match = discover(inputs, alternatives=True)[0]
        z = (
            zshort
            if length == 256
            else torch.cat(
                [model(b)["logits"] for b in inputs.split(max(1, 2048 // length))]
            ).reshape_as(zshort)
        )

        def mix(logits, keys, n):
            return policy(logits.reshape(-1, n, 256), keys).reshape_as(zshort)

        values = {
            "base": bpb(z.log_softmax(-1), y),
            "both": bpb(mix(z, match, length), y),
            "model_only": bpb(mix(z, mshort, 256), y),
            "history_only": bpb(mix(zshort, match, length), y),
        }
        if length == 256:
            for key in ("model_only", "history_only"):
                torch.testing.assert_close(values[key], values["both"])
        rows[str(length)] = {
            key: [float(t) for t in v.tolist()] for key, v in values.items()
        }
    return rows


def run(base, output):
    test, digest = tiny_shakespeare_bytes("test", offline=True)
    q = json.loads((output / "quality.json").read_text())
    xy = test.unfold(0, 4097, 4096)
    x, y = xy[:, :-1].contiguous().cuda(), xy[:, 1:].contiguous().cuda()
    sha = hashlib.sha256(y.cpu().numpy().tobytes()).hexdigest()
    rows, means = {}, {}
    for arm in q["means"]:
        for seed in SEEDS:
            name = f"{arm}_{seed}"
            model, r = student(base, output, arm, seed)
            ref = q["rows"][name]
            if (
                r["checkpoint_sha256"] != ref["training"]["checkpoint_sha256"]
                or sha != ref["test"]["4096"]["target_sha256"]
            ):
                raise ValueError("checkpoint or data mismatch")
            p = policy_for(base, output, arm, seed)
            parts = score_context(model, p, x, y)
            for k, metric in (("base", "base_bpb"), ("both", "integrated_bpb")):
                if abs(mean(parts["4096"][k]) - ref["test"]["4096"][metric]) > 1e-5:
                    raise ValueError("inconsistent 4K result")
            rows[name] = parts
        means[arm] = {
            str(n): {
                k: mean(v for seed in SEEDS for v in rows[f"{arm}_{seed}"][str(n)][k])
                for k in ("base", "both", "model_only", "history_only")
            }
            for n in LENGTHS
        }
        print(arm, means[arm]["256"], means[arm]["4096"], flush=True)
    write_json(
        output / "context.json",
        {
            "test_sha256": digest,
            "target_sha256": sha,
            "targets": y.numel(),
            "means": means,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.base, a.output)

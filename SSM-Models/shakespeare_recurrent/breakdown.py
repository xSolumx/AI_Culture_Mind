"""Locate paired changes in test loss. Category labels never enter a model."""

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import torch
from pure_f4_delta_ssm_v1_3.data import tiny_shakespeare_bytes
from pure_f4_delta_ssm_v1_3.dynamic_keys import discover
from pure_f4_delta_ssm_v1_3.lean_quality import write_json
from torch.nn import functional as F

from .evaluate import policy_for, student, windows
from .train import SEEDS


def categories(data):
    text = bytes(data.tolist())
    speaker = torch.zeros(len(text), dtype=torch.bool)
    for match in re.finditer(rb"(?m)^[A-Z][A-Z .'&-]*:$", text):
        speaker[match.start() : match.end()] = True
    letter = ((data >= 65) & (data <= 90)) | ((data >= 97) & (data <= 122))
    space = (data == 10) | (data == 32)
    initial = letter & ~F.pad(letter[:-1], (1, 0))
    return {
        "speaker": speaker,
        "word_start": initial & ~speaker,
        "word_rest": letter & ~initial & ~speaker,
        "whitespace": space & ~speaker,
        "other": ~(space | letter | speaker),
    }


def summarize(loss, mask):
    means = loss.mean(0)
    return {
        key: {
            "targets": int(m.sum()),
            "bpb": float(means[m].mean()),
            "per_seed": [float(x[m].mean()) for x in loss],
        }
        for key, m in mask.items()
    }


def paired_differences(blocks):
    """Resample contiguous runs of eight reset windows, keeping the seeds fixed."""
    rng = np.random.default_rng(8123)
    n = len(blocks["duet"])
    starts = rng.integers(n, size=(10000, (n + 7) // 8))
    idx = ((starts[..., None] + np.arange(8)) % n).reshape(10000, -1)[:, :n]
    result = {}
    for key, values in blocks.items():
        if not key.startswith(("light", "extended")):
            continue
        for name in ("duet", "siso"):
            ref = name + ("_copy" if key.endswith("_copy") else "")
            gap = values - blocks[ref]
            result[f"{key}_minus_{ref}"] = {
                "bpb": float(gap.mean()),
                "windows_won": int((gap < 0).sum()),
                "resampled_95": np.quantile(gap[idx].mean(1), [0.025, 0.975]).tolist(),
            }
    return result


@torch.inference_mode()
def breakdown(base, output):
    scores = json.loads((output / "quality.json").read_text())
    test, digest = tiny_shakespeare_bytes("test", offline=True)
    if scores["test_sha256"] != digest:
        raise ValueError("wrong split")
    n = 256 * ((len(test) - 1) // 256)
    mask = {k: v[1 : n + 1] for k, v in categories(test).items()}
    if not torch.all(sum(mask.values()) == 1):
        raise ValueError("categories do not partition the corpus")
    rows = {}
    blocks = {}
    for arm in scores["means"]:
        raw, copy = [], []
        for seed in SEEDS:
            m, r = student(base, output, arm, seed)
            ref = scores["rows"][f"{arm}_{seed}"]
            if r["checkpoint_sha256"] != ref["training"]["checkpoint_sha256"]:
                raise ValueError("wrong checkpoint")
            policy = policy_for(base, output, arm, seed)
            parts = []
            for x, y in windows(test, 256):
                x, y = x.cuda(), y.cuda()
                z = m(x)["logits"]
                p = policy(z, discover(x, alternatives=True)[0])
                parts.append(
                    torch.stack(
                        [
                            -s.gather(-1, y[..., None]).flatten()
                            for s in (z.log_softmax(-1), p)
                        ]
                    )
                )
            losses = torch.cat(parts, dim=1).cpu().double() / math.log(2)
            for arr, k, store in zip(
                losses, ("base_bpb", "integrated_bpb"), (raw, copy), strict=True
            ):
                if abs(float(arr.mean()) - ref["test"]["256"][k]) > 1e-5:
                    raise ValueError("inconsistent per-position losses")
                store.append(arr)
        for name, losses in ((arm, raw), (arm + "_copy", copy)):
            rows[name] = summarize(torch.stack(losses), mask)
            blocks[name] = torch.stack(losses).mean(0).reshape(-1, 256).mean(1).numpy()
            print(name, [round(d["bpb"], 4) for d in rows[name].values()], flush=True)
    write_json(
        output / "breakdown.json",
        {
            "test_sha256": digest,
            "length": 256,
            "rows": rows,
            "seed_mean_window_bpb": {k: v.tolist() for k, v in blocks.items()},
            "paired": paired_differences(blocks),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    breakdown(a.base, a.output)

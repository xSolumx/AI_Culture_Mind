"""Measure retrieval and reply discrimination against frozen contemporaneous controls."""

import argparse
import itertools
import math
import re
from pathlib import Path
from statistics import mean

import torch
from pure_f4_delta_ssm_v1_3.data import tiny_shakespeare_bytes
from pure_f4_delta_ssm_v1_3.lean_quality import environment, write_json

from ..train import SEEDS
from .memory import encode
from .train import digest, load_key, model_pair

HEADER = re.compile(rb"(?:\A|\n\n)([A-Z][A-Za-z .,&'-]{0,48}):\n")


def turns(text):
    return [(m.start(1), m.end(), m[1]) for m in HEADER.finditer(text)]


def contrasts(text):
    """Non-overlapping paired histories. The identical reply starts at both offsets."""
    events = turns(text)
    result = []
    for (start, end, name), (next_start, _, _) in itertools.pairwise(events):
        body = text[end:next_start].rstrip()
        if end < 512 or len(body) < 12:
            continue
        options = [
            q for _, q, n in events if n == name and q >= 512 and abs(q - end) >= 640
        ]
        if not options:
            continue
        other = min(options, key=lambda q: (q > end, abs(q - end)))
        result.append((end, other, min(len(body), 64)))
    return result


def header_mask(text):
    mask = torch.zeros(len(text), dtype=torch.bool)
    for i, j, _ in turns(text):
        mask[i : j - 1] = True
    return mask


def summary(v):
    return {"mean": float(v.double().mean()), "n": v.numel()}


def predictions(pair, keys, x, start=0, details=False):
    model, policy = pair
    h, bare, base, match = encode(model, x, policy)
    learned, fixed = keys[:2]
    scores = {
        "bare": bare[:, start:],
        "exact": base[:, start:],
        "fixed": fixed.read(h, x, bare, base, start=start),
        "same": learned.read(h, x, bare, base, mode="same", start=start),
    }
    full = learned.read(h, x, bare, base, start=start, details=details)
    scores["learned"] = full[0] if details else full
    if len(keys) == 3:
        prefix = learned.read(h, x, bare, base) if start else scores["learned"]
        scores["error"] = keys[2].read(h, x, prefix, start=start)
        scores["error_same"] = keys[2].read(h, x, prefix, start=start, mode="same")
        same_prefix = (
            learned.read(h, x, bare, base, mode="same") if start else scores["same"]
        )
        scores["both_same"] = keys[2].read(h, x, same_prefix, start=start, mode="same")
    return scores, match, full[1] if details else None


@torch.inference_mode()
def language(pair, keys, data, length):
    xy = data.unfold(0, length + 1, length)
    head = header_mask(bytes(data.tolist()))[1 : 1 + len(xy) * length].cuda()
    losses = {}
    stats = []
    missing = []
    same = []
    for row in xy.split(1 if length == 4096 else 8):
        x, y = row[:, :-1].cuda(), row[:, 1:].cuda()
        scores, match, extra = predictions(pair, keys, x, details=True)
        for name, z in scores.items():
            losses.setdefault(name, []).append(
                -z.gather(2, y[..., None]).flatten() / math.log(2)
            )
        options = match.alternatives
        hit = ((options[..., 0] == y[..., None]) & (options[..., 1] > 0)).any(-1)
        missing.append(~hit.flatten())
        top = extra[..., 3].long()
        same.append((x.gather(1, top) == x).flatten())
        stats.append(extra.flatten(0, 1))
    missed = torch.cat(missing)
    masks = {
        "full": torch.ones_like(head),
        "headers": head,
        "dialogue": ~head,
        "no_correct_candidate": missed & ~head,
        "correct_candidate": ~missed & ~head,
    }
    stat = torch.cat(stats)
    used = stat[:, 0] > 0.01
    return {
        "target_hash": digest(xy[:, 1:]),
        "losses": {
            name: {k: summary(torch.cat(pieces)[mask]) for k, mask in masks.items()}
            for name, pieces in losses.items()
        },
        "mean_pointer_mass": float(stat[:, 0].mean()),
        "mean_cross_mass": float(stat[:, 1].mean()),
        "active": int(used.sum()),
        "active_top_cross": int((used & ~torch.cat(same)).sum()),
    }


@torch.inference_mode()
def replies(pair, keys, data):
    cases = contrasts(bytes(data.tolist()))
    rows = []
    for offset in range(0, len(cases), 12):
        group = cases[offset : offset + 12]
        examples = []
        for a, b, n in group:
            for end in (a, b):
                example = torch.cat(
                    (data[end - 512 : end], data[a : a + n], data.new_zeros(64 - n))
                )
                examples.append(example)
        tokens = torch.stack(examples).cuda()
        scores, _, _ = predictions(pair, keys, tokens[:, :-1], start=511)
        loss = {
            k: (-z.gather(-1, tokens[:, 512:, None]).squeeze(-1) / math.log(2)).cpu()
            for k, z in scores.items()
        }
        for i, (a, b, n) in enumerate(group):
            rows.append(
                {
                    "offset": a,
                    "distractor": b,
                    "bytes": n,
                    "bpb": {
                        k: v[2 * i : 2 * i + 2, :n].mean(1).tolist()
                        for k, v in loss.items()
                    },
                }
            )
    metrics = {}
    for name in rows[0]["bpb"]:
        real, wrong = zip(*(r["bpb"][name] for r in rows), strict=True)
        metrics[name] = {
            "bpb": mean(real),
            "margin": mean(wrong) - mean(real),
            "preferred": sum(a < b for a, b in zip(real, wrong, strict=True)),
            "n": len(real),
        }
    return {"metrics": metrics, "cases": rows}


def run(root, folder, split, seeds, errors=False):
    data, sha = tiny_shakespeare_bytes(split, offline=True)
    records = []
    for seed in seeds:
        model, policy, meta = model_pair(root, seed)
        learned, a = load_key(folder, seed)
        fixed, b = load_key(folder, seed, "fixed")
        if a["schedule_sha256"] != b["schedule_sha256"] or any(
            r["base_sha256"] != meta["checkpoint_sha256"]
            or r["steps"] != 900
            or r["train_sha256"] != meta["train_sha256"]
            for r in (a, b)
        ):
            raise ValueError("key training mismatch")
        pair, keys = (model, policy), (learned, fixed)
        result = {"seed": seed, "training": [a, b]}
        if errors:
            error, c = load_key(folder, seed, "error")
            keys = (*keys, error)
            result["training"].append(c)
        for length in (4096, 256):
            row = language(pair, keys, data, length)
            result[str(length)] = row
            print(
                seed,
                length,
                {
                    k: [
                        round(x[m]["mean"], 6)
                        for m in ("full", "dialogue", "no_correct_candidate")
                    ]
                    for k, x in row["losses"].items()
                },
                row["mean_pointer_mass"],
                row["mean_cross_mass"],
                flush=True,
            )
        result["replies"] = replies(pair, keys, data)
        print(seed, result["replies"]["metrics"], flush=True)
        records.append(result)
    write_json(
        folder / (split + ("_errors" if errors else "") + ".json"),
        {"environment": environment(), "split": split, "sha256": sha, "rows": records},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("split", choices=("validation", "test"))
    p.add_argument("--errors", action="store_true")
    a = p.parse_args()
    run(a.root, a.folder, a.split, SEEDS, a.errors)

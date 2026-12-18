"""Held-out paired evaluation of frozen dynamic-key models on SM75."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from .benchmark_train import _file_sha256, _seed_all
from .data import tiny_shakespeare_bytes
from .dynamic_eval import calibrate, load_dynamic, score_text
from .dynamic_keys import SuffixPolicy
from .dynamic_train import DEEP, FRESH, MAMBA, build
from .lean_quality import SEEDS, batches, configuration, environment, revision, write_json


def test_samples(stream):
    steps = (len(stream) - 1) // 128
    seq = stream[:128 * steps + 1].unfold(0, 129, 128)
    return [(xy[:, :-1], xy[:, 1:]) for xy in seq.split(4)]


def overlap(seed, width, offset, batch=64):
    """Every byte participates in one alphabet. No compiled memory is used for labels."""
    gen = torch.Generator().manual_seed(seed + width * 17000 + offset)
    x = torch.randint(64, (batch, 4096), generator=gen) + offset
    records = torch.rand(batch, 64, generator=gen).argsort(1)[:, :8] + offset
    shared = torch.randint(64, (batch, 1), generator=gen) + offset
    keys = torch.randint(64, (batch, 8, width), generator=gen) + offset
    keys[:, :, 0] = records
    keys[:, :, -1] = shared
    vals = torch.rand(batch, 64, generator=gen).argsort(1)[:, :9] + offset
    changed = torch.randint(8, (batch,), generator=gen)
    rows = torch.arange(batch)
    query = torch.where(rows < batch // 2, changed,
                        (changed + torch.randint(1, 8, (batch,), generator=gen)) % 8)
    for j in range(9):
        t = 11 * j + 3
        x[:, t:t + width] = keys[:, j] if j < 8 else keys[rows, changed]
        x[:, t + width] = vals[:, j]
    x[:, -width:] = keys[rows, query]
    # Any exact repeat in filler also writes a new successor.
    windows = x.unfold(1, width, 1)[:, :-1]
    hit = windows.eq(x[:, None, -width:]).all(-1)
    last = (hit * torch.arange(hit.shape[1])).amax(1)
    return x, x[rows, last + width], int((last > 91).sum())


@torch.inference_mode()
def stress(model, seed):
    scores = []
    for offset in (64, 160):
        for width in (2, 3, 4):
            x, targets, incidental = overlap(seed, width, offset)
            counts = [0, 0, 0]
            for part, y in zip(x.split(16), targets.split(16), strict=True):
                result = model(part.cuda())
                match = result["match"]
                for i, pred in enumerate((result["logits"][:, -1].argmax(-1), match.value[:, -1],
                                          match.alternatives[:, -1, width - 1, 0])):
                    counts[i] += int(pred.eq(y.cuda()).sum())
            if counts[2] != len(x):
                raise AssertionError("known-width candidate disagrees with brute-force labels")
            scores.append(dict(offset=offset, width=width, total=len(x), integrated=counts[0],
                               longest=counts[1], known_width=counts[2], incidental=incidental))
    return scores


@torch.inference_mode()
def stream_check(model, stream):
    x = stream[:4128].cuda()[None]
    expected = model(x)["logits"]
    states, parts = None, []
    for part in (x[:, :4096], *x[:, 4096:].split(1, dim=1)):
        out = model(part, states)
        states = out["states"]
        parts.append(out["logits"])
    actual = torch.cat(parts, 1)
    delta = (actual - expected).abs()
    tensors = [t for s in states[:-1] for t in (s.memory, s.convolution)] + [states[-1].history]
    size = sum(t.untyped_storage().nbytes() for t in tensors)
    if size != sum(t.numel() * t.element_size() for t in tensors):
        raise AssertionError("excess backing storage")
    return dict(cache_bytes=size, max_log_error=float(delta.max()),
                top_changes=int((actual.argmax(-1) != expected.argmax(-1)).sum()))


def read_checked(source, seed, report):
    path = source / f"dynamic_{seed}.pt"
    row, = [r for r in report["results"] if r["seed"] == seed]
    if _file_sha256(path) != row["checkpoint_sha256"]:
        raise ValueError("integrated model digest mismatch")
    return load_dynamic(path).cuda()


def run(root, output):
    start, env = revision(), environment()
    output.mkdir(parents=True, exist_ok=False)
    train, _ = tiny_shakespeare_bytes("train", offline=True)
    valid, _ = tiny_shakespeare_bytes("validation", offline=True)
    paired = json.loads((root / "harmonic/paired.json").read_text())
    selected = json.loads((root / "deep/dynamic.json").read_text())
    compact = json.loads((root / "selector/dynamic.json").read_text())
    if any(r["environment"] != env for r in (paired, selected, compact)):
        raise ValueError("environment drift")
    # Finish calibration for the Mamba controls before opening the test split.
    controls = {}
    for seed in FRESH:
        row, = [r[MAMBA] for r in paired["results"] if r[MAMBA]["seed"] == seed]
        path = root / "harmonic" / f"{MAMBA}_{seed}.pt"
        if _file_sha256(path) != row["checkpoint_sha256"]:
            raise ValueError("Mamba digest mismatch")
        base = build(MAMBA, seed)
        base.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["state_dict"])
        _seed_all(seed)
        model = SimpleNamespace(backbone=base.cuda().eval().requires_grad_(False),
                                policy=SuffixPolicy().eval().cuda(), select_length=True)
        calibrate(model, train, seed)
        controls[seed] = model
        torch.save(model.policy.state_dict(), output / f"mamba_policy_{seed}.pt")
    test, sha = tiny_shakespeare_bytes("test", offline=True)
    samples = test_samples(test)
    results = []
    for seed in (*FRESH, *SEEDS):
        group = "deep" if seed in FRESH else "selector"
        report = selected if group == "deep" else compact
        model = read_checked(root / group, seed, report)
        row = dict(seed=seed, group=group, test=score_text(model, samples),
                   stress=stress(model, seed), streaming=stream_check(model, valid))
        if group == "deep":
            ctrl = controls[seed]
            row["mamba_test"] = score_text(ctrl, samples)
            row["mamba_validation"] = score_text(ctrl, batches(configuration(seed, MAMBA), valid))
            row["control_sha256"] = _file_sha256(output / f"mamba_policy_{seed}.pt")
            validation = row["mamba_validation"]
            m, = [r[MAMBA] for r in paired["results"] if r[MAMBA]["seed"] == seed]
            if abs(m["validation_bpb"] - validation["base_bpb"]) > 1e-5:
                raise ValueError("baseline replay drift")
        print(seed, row["test"], row.get("mamba_test"), row["streaming"], flush=True)
        results.append(row)
    if len({v["target_sha256"] for r in results for k, v in r.items()
            if k in ("test", "mamba_test")}) != 1 or start != revision():
        raise RuntimeError("test stream or source drift")
    write_json(output / "confirmation.json", dict(
        revision=start, environment=env, results=results, test_split_sha256=sha,
        source_reports={p: _file_sha256(root / p) for p in (
            "harmonic/paired.json", "deep/dynamic.json", "selector/dynamic.json")},
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.root, args.output)

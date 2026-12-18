"""Score frozen Shakespeare runs and compare batch-one SM75 graph decoders."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import tiny_shakespeare_bytes
from .lean_quality import environment, revision, write_json
from .trefoil import Trefoil
from .trefoil_decode import Decoder, prefill
from .trefoil_train import ARMS, restore, score

SEEDS = (3109, 3119, 3137)
REPEAT = ("independent", "duet", "student", "mamba3")


def load_reports(root):
    rows = {}
    for seed in SEEDS:
        paired = set()
        for arm in (ARMS if seed == 3109 else REPEAT):
            key = f"{arm}_{seed}"
            report = json.loads((root / "cohort" / (key + ".json")).read_text())
            if (report["arm"], report["seed"], report["steps"], report["tokens"]) != (
                    arm, seed, 3000, 6144000):
                raise ValueError("unexpected training cell")
            paired.add(report["training_target_sha256"])
            rows[key] = report
        if len(paired) != 1:
            raise ValueError("different training targets")
        if rows[f"student_{seed}"]["teacher_sha256"] != rows[f"independent_{seed}"]["checkpoint_sha256"]:
            raise ValueError("teacher mismatch")
    long = json.loads((root / "extended" / "mamba3_3109.json").read_text())
    if (long["arm"], long["seed"], long["steps"], long["tokens"]) != ("mamba3", 3109, 6000, 12288000):
        raise ValueError("unexpected extended run")
    rows["extended_3109"] = long
    for seed in SEEDS:
        for folder, arm, teacher in (("distilled", "mamba3", "independent"),
                                     ("shared", "student", "future")):
            if folder == "shared" and seed != 3109:
                continue
            paired = rows[f"{arm}_{seed}"]
            row = json.loads((root / folder / f"{arm}_{seed}.json").read_text())
            if (any(row[k] != paired[k] for k in ("arm", "seed", "training_target_sha256",
                                                   "tokens", "steps", "cfg", "parameters"))
                    or row["teacher_sha256"] != rows[f"{teacher}_{seed}"]["checkpoint_sha256"]):
                raise ValueError("incorrect distillation control")
            rows[f"{folder}_{seed}"] = row
    for k in ("train_sha256", "validation_sha256", "optimizer"):
        if len({r[k] for r in rows.values()}) != 1:
            raise ValueError("inconsistent " + k)
    if len({r["validation"]["target_sha256"] for r in rows.values()}) != 1:
        raise ValueError("validation targets differ")
    return rows


def elapsed(fn, n):
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - start) / n


def size(tensors):
    return sum(t.numel() * t.element_size() for t in tensors)


@torch.inference_mode()
def measure(model, stream, fused=False, passes=None, policy=None):
    from .dynamic_keys import discover
    x = stream[:257].unsqueeze(0).cuda()
    prefix, tokens = x[:, :128], x[:, 128:256].split(1, 1)
    full = model(x[:, :256], **({} if passes is None else dict(passes=passes)))["logits"]
    if policy is not None:
        full = policy(full, discover(x[:, :256], alternatives=True)[0])
    expected = full[:, 128:]
    target = x[:, 129:257].flatten()
    decoder = Decoder(model, prefix, passes, fused=fused, policy=policy)
    original = [t.clone() for t in decoder.tensors]

    def restore_cache():
        for t, saved in zip(decoder.tensors, original, strict=True):
            t.copy_(saved)

    def replay():
        for token in tokens:
            decoder.step(token)

    def generate():
        logits = decoder.initial
        for _ in tokens:
            logits = decoder.step(logits.argmax(-1))

    def run_prefill():
        logits, _, _ = prefill(model, prefix, passes)
        if policy is not None:
            from .trefoil_copy import CopyStep
            CopyStep(policy, prefix)
            policy(logits, discover(prefix, alternatives=True)[0])

    actual = torch.cat([decoder.step(t).clone() for t in tokens], 1)
    diff = (actual - expected).abs()
    if not torch.isfinite(actual).all():
        raise RuntimeError("nonfinite cached prediction")
    if isinstance(model, Trefoil):
        torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4)
    # Record native SISO drift. Its upstream query read is lower precision.
    trace_bpb = [float(F.cross_entropy(z[0], target)) / math.log(2) for z in (expected, actual)]
    if abs(trace_bpb[0] - trace_bpb[1]) > 0.02:
        raise RuntimeError(f"excessive loss drift on decode trace {trace_bpb}")
    for _ in range(4):
        run_prefill()
    for _ in range(2):
        restore_cache()
        replay()
        restore_cache()
        generate()
    decode_ms, prefill_ms, greedy_ms = [], [], []
    for _ in range(9):
        restore_cache()
        decode_ms.append(elapsed(replay, 1) / len(tokens))
        restore_cache()
        greedy_ms.append(elapsed(generate, 1) / len(tokens))
        prefill_ms.append(elapsed(run_prefill, 20))
    return dict(fused=fused, passes=passes, prefix=128, steps=128, batch=1,
                trace_full_bpb=trace_bpb[0], trace_cached_bpb=trace_bpb[1],
                max_logit_error=float(diff.max()), mean_logit_error=float(diff.mean()),
                top_changes=int((actual.argmax(-1) != expected.argmax(-1)).sum()),
                state_bytes=size(decoder.tensors),
                extra_table_bytes=size(decoder.fast.tables) if fused else 0,
                decode_samples_ms=decode_ms, prefill_samples_ms=prefill_ms,
                greedy_samples_ms=greedy_ms, median_greedy_ms=statistics.median(greedy_ms),
                median_decode_ms=statistics.median(decode_ms),
                median_prefill_ms=statistics.median(prefill_ms))


def timing(root):
    stream, digest = tiny_shakespeare_bytes("validation", offline=True)
    results = {}
    for seed in SEEDS:
        arms = list(REPEAT) if seed == 3109 else ["student", "mamba3"]
        arms.append("distilled")
        if seed == 3119:
            arms.reverse()
        if seed == 3109:
            arms += ["single", "future"]
        for arm in arms:
            model = (restore(root / "distilled", "mamba3", seed) if arm == "distilled"
                     else restore(root / "cohort", arm, seed))
            modes = [False, True] if seed == 3109 else [True]
            for fused in (modes if isinstance(model, Trefoil) else [False]):
                key = f"{arm}_{seed}" + ("_fused" if fused else "")
                result = measure(model, stream, fused=fused)
                results[key] = result
                print(key, result["median_decode_ms"], result["median_prefill_ms"],
                      result["top_changes"], flush=True)
            if arm == "future":
                results["future_3109_exit2_fused"] = measure(model, stream, fused=True, passes=2)
    return dict(validation_sha256=digest, rows=results)


def evaluate(root):
    rows = load_reports(root)
    test, digest = tiny_shakespeare_bytes("test", offline=True)
    for key, row in rows.items():
        name = key.split("_")[0]
        folder = name if name in ("extended", "shared", "distilled") else "cohort"
        model = restore(root / folder, row["arm"], row["seed"])
        row["test"] = {str(length): score(model, test, length) for length in (256, 128)}
        print(key, [entry["bpb"][-1] for entry in row["test"].values()], flush=True)
    for length in ("256", "128"):
        if len({r["test"][length]["target_sha256"] for r in rows.values()}) != 1:
            raise ValueError("different test targets")
    means = {}
    for arm in (*REPEAT, "distilled"):
        group = [rows[f"{arm}_{s}"] for s in SEEDS]
        means[arm] = dict(validation=statistics.mean(r["validation"]["bpb"][-1] for r in group),
                          **{f"test_{n}": statistics.mean(r["test"][n]["bpb"][-1] for r in group)
                             for n in ("128", "256")})
    return dict(test_sha256=digest, rows=rows, means=means)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=("timing", "evaluate"))
    args = parser.parse_args()
    head, env = revision(), environment()
    path = args.root / (args.mode + ".json")
    if path.exists():
        raise FileExistsError(path)
    result = (timing if args.mode == "timing" else evaluate)(args.root)
    if revision() != head:
        raise RuntimeError("checkout drift")
    write_json(path, dict(revision=head, environment=env, **result))

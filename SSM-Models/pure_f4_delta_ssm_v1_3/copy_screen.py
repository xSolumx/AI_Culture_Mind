"""Exploratory direct-copy diagnostic with identical examples and no write labels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .benchmark_train import TrainingConfig, _build_model, _file_sha256, _seed_all
from .copy_memory import ByteCopyHead
from .lean_history import LENGTHS
from .lean_quality import ROOT, environment, revision, write_json
from .model import parameter_count
from .protected_recall import SEEDS, evaluate, examples, passed

ORIGINAL = ROOT / "artifacts/protected_recall_sm75_2026-12-18.json"


@torch.inference_mode()
def transfer(model, seed: int):
    """Hold the final query fixed and exchange key IDs in the prefix only."""
    model.eval()
    rng = torch.Generator().manual_seed(seed + 70_000)
    hits = torch.zeros(5, device="cuda", dtype=torch.int64)
    for _ in range(8):
        x, y, _ = examples(32, 4096, rng)
        x, y = x.cuda(), y.cuda()
        keys = (x == 1) | (x == 2)
        other = keys & x.ne(x[:, -1:])
        last = (other * torch.arange(4096, device=x.device)).amax(dim=1)
        swapped_target = x[torch.arange(32, device=x.device), last + 1]
        assert (swapped_target != y).all()
        swapped = torch.where(keys, 3 - x, x)
        swapped[:, -1] = x[:, -1]
        unseen_value = torch.where((x >= 16) & (x < 24), x + 64, x)
        unseen_key = torch.where(keys, x + 100, x)
        for j, (tokens, target) in enumerate((
            (x, y), (swapped, swapped_target), (unseen_value, y + 64), (unseen_key, y)
        )):
            prediction = model(tokens)["logits"][:, -1].argmax(-1)
            hits[j] += (prediction == target).sum()
            if j == 0:
                original = prediction
            elif j == 1:
                hits[4] += ((original == y) & (prediction == target)).sum()
    return dict(zip(("original", "swapped", "unseen_values", "unseen_keys", "both_correct"),
                    (hits.float() / 256).tolist(), strict=True))


def run(output: Path, *, joint: bool = False, standalone: Path | None = None, pointer: bool = False):
    if pointer and not joint:
        raise ValueError("pointer requires a joint model")
    start, env = revision(), environment()
    original = json.loads(ORIGINAL.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for seed in SEEDS:
        _seed_all(seed)
        rng = torch.Generator().manual_seed(seed)
        if joint:
            cfg = TrainingConfig(d_model=64, layers=2, memory_width=8, update_rank=1,
                                 channel_mixer="swiglu", readout_mode="vector", seed=seed,
                                 batch_size=32, sequence_length=64, steps=600)
            model = _build_model("pointer_delta" if pointer else "copy_delta", cfg).cuda()
            head = model.copy_head
            groups = [{"params": model.backbone.parameters(), "lr": 0.003},
                      {"params": model.strength.parameters()}, {"params": head.parameters()}]
        else:
            model = head = ByteCopyHead().cuda()
            groups = model.parameters()
        optimizer = torch.optim.AdamW(groups, lr=0.01, weight_decay=0.01)
        losses = {}
        digest = hashlib.sha256()
        for step in range(1, 601):
            head.relaxation = min(1.0, max(0.0, (500 - step) / 200))
            x, y, _ = examples(32, 64, rng)
            digest.update(x.numpy().tobytes())
            digest.update(y.numpy().tobytes())
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x.cuda())["logits"][:, -1], y.cuda())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if step == 1 or step % 100 == 0:
                losses[step] = float(loss.detach())
        path = output / f"copy_{seed}.pt"
        torch.save(model.state_dict(), path)
        scores = {str(length): evaluate(model, seed, length, copy_only=True) for length in LENGTHS}
        ref, = [r for r in original["results"] if r["seed"] == seed and r["arm"] == "protected_delta"]
        if (ref["training_sha256"] != digest.hexdigest()
                or any(s["examples_sha256"] != ref["scores"][k]["examples_sha256"]
                       for k, s in scores.items())):
            raise RuntimeError("example drift")
        print(seed, losses, scores["4096"], flush=True)
        row = dict(seed=seed, losses=losses, scores=scores, parameters=parameter_count(model),
                   training_sha256=digest.hexdigest(), checkpoint_sha256=_file_sha256(path),
                   transfer=transfer(model, seed))
        if standalone is not None:
            report = standalone / "copy.json"
            if json.loads(report.read_text(encoding="utf-8")).get("joint", False):
                raise ValueError("expected a standalone copy report")
            old, = [r for r in json.loads(report.read_text())["results"] if r["seed"] == seed]
            original_path = standalone / path.name
            if _file_sha256(original_path) != old["checkpoint_sha256"]:
                raise ValueError("standalone checkpoint mismatch")
            isolated = ByteCopyHead().cuda()
            isolated.load_state_dict(torch.load(original_path, weights_only=True, map_location="cpu"))
            row["standalone_transfer"] = transfer(isolated, seed)
        print("Transfer", seed, row["transfer"], flush=True)
        results.append(row)
    if start != revision():
        raise RuntimeError("source drift")
    write_json(output / "copy.json", dict(
        revision=start, environment=env, results=results, joint=joint, pointer=pointer,
        passed=all(map(passed, results)),
        reference_sha256=_file_sha256(ORIGINAL),
        sources={n: _file_sha256(ROOT / n) for n in ("copy_screen.py", "copy_memory.py", "protected_recall.py")},
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--joint", action="store_true")
    parser.add_argument("--pointer", action="store_true")
    parser.add_argument("--standalone", type=Path)
    args = parser.parse_args()
    run(args.output, joint=args.joint, standalone=args.standalone, pointer=args.pointer)

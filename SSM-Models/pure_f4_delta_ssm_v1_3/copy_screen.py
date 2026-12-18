"""Exploratory direct-copy diagnostic with identical examples and no write labels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .benchmark_train import _file_sha256, _seed_all
from .copy_memory import ByteCopyHead
from .lean_history import LENGTHS
from .lean_quality import ROOT, environment, revision, write_json
from .model import parameter_count
from .protected_recall import SEEDS, evaluate, examples, passed

ORIGINAL = ROOT / "artifacts/protected_recall_sm75_2026-12-18.json"


def run(output: Path):
    start, env = revision(), environment()
    original = json.loads(ORIGINAL.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for seed in SEEDS:
        _seed_all(seed)
        rng = torch.Generator().manual_seed(seed)
        model = ByteCopyHead().cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.01)
        losses = {}
        digest = hashlib.sha256()
        for step in range(1, 601):
            model.relaxation = min(1.0, max(0.0, (500 - step) / 200))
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
        scores = {str(length): evaluate(model, seed, length) for length in LENGTHS}
        ref, = [r for r in original["results"] if r["seed"] == seed and r["arm"] == "protected_delta"]
        if (ref["training_sha256"] != digest.hexdigest()
                or any(s["examples_sha256"] != ref["scores"][k]["examples_sha256"]
                       for k, s in scores.items())):
            raise RuntimeError("example drift")
        print(seed, losses, scores["4096"], flush=True)
        results.append(dict(seed=seed, losses=losses, scores=scores, parameters=parameter_count(model),
                            training_sha256=digest.hexdigest(), checkpoint_sha256=_file_sha256(path)))
    if start != revision():
        raise RuntimeError("source drift")
    write_json(output / "copy.json", dict(
        revision=start, environment=env, results=results, passed=all(map(passed, results)),
        reference_sha256=_file_sha256(ORIGINAL),
        sources={n: _file_sha256(ROOT / n) for n in ("copy_screen.py", "copy_memory.py", "protected_recall.py")},
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)

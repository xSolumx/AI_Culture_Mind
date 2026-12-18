"""Three-seed development screen with the lean cohort's exact byte streams."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import torch

from .benchmark_train import _build_model, _evaluate, _file_sha256, _run_one
from .data import tiny_shakespeare_bytes
from .lean_quality import (
    DECAY, FULL, MAMBA, ROOT, SEEDS, batches, configuration, environment,
    revision, sources, write_json,
)

ACTIVE = "protected_delta"
CONTROL = "working_delta"
LOCAL = "local_delta"
HISTORICAL = ROOT / "artifacts/lean_e6_quality_sm75_2026-12-18.json"


def run(output: Path, *, local_only: bool = False, with_copy: bool = False, pointer: bool = False):
    with_copy = with_copy or pointer
    start = revision()
    env = environment()
    train, train_sha = tiny_shakespeare_bytes("train", offline=True)
    valid, valid_sha = tiny_shakespeare_bytes("validation", offline=True)
    previous = json.loads(HISTORICAL.read_text(encoding="utf-8"))
    meta = previous["training"]
    if (env != meta["environment"] or train_sha != meta["train_sha256"]
            or valid_sha != meta["validation_sha256"]):
        raise ValueError("historical environment or dataset mismatch")
    historical = {(c["config"]["seed"], c["row"]["name"]): c for c in previous["cells"]}
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for i, seed in enumerate(SEEDS):
        cfg = configuration(seed, FULL)
        if local_only or with_copy:
            cfg = replace(cfg, update_rank=1)
        validation = batches(cfg, valid)
        targets = torch.cat([y.flatten() for _, y in validation])
        data_sha = hashlib.sha256(targets.numpy().tobytes()).hexdigest()
        controls = {}
        for arm in (FULL, DECAY, MAMBA):
            old = historical[seed, arm]
            if old["config"] != asdict(configuration(seed, arm)):
                raise ValueError("historical configuration mismatch")
            controls[arm] = old["row"]["final_bits_per_byte"]
        rows = {}
        arms = (ACTIVE, CONTROL) if i != 1 else (CONTROL, ACTIVE)
        if local_only or with_copy:
            arms = ("pointer_delta" if pointer else "copy_delta" if with_copy else LOCAL,)
        for arm in arms:
            print(f"Training {seed} {arm}", flush=True)
            path = output / f"{arm}_seed{seed}.pt"
            if path.exists():
                raise FileExistsError(path)
            row = _run_one(arm, cfg, train, validation, torch.device("cuda"), "eager", output)
            if (row["cache_scalars"] != (1765 if with_copy else 1656)
                    or abs(row["parameters"] / 808176 - 1) > 0.01
                    or _file_sha256(path) != row["checkpoint_sha256"]
                    or any(row["training_target_sha256"] != historical[seed, a]["row"][
                        "training_target_sha256"] for a in controls)):
                raise ValueError("budget, target or checkpoint drift")
            weights = torch.load(path, weights_only=True, map_location="cpu")["model"]
            for replay in ([arm, CONTROL] if arm == ACTIVE else [arm]):
                model = _build_model(replay, cfg)
                model.load_state_dict(weights, strict=True)
                score = _evaluate(model.cuda(), validation, torch.device("cuda")) / math.log(2)
                if replay == arm and abs(score - row["final_bits_per_byte"]) > 1e-5:
                    raise ValueError("validation replay drift")
                row[f"replay_{replay}_bpb"] = score
                if with_copy:
                    row["replay_backbone_bpb"] = _evaluate(
                        model.backbone, validation, torch.device("cuda")
                    ) / math.log(2)
            rows[arm] = row
            print(seed, arm, row["final_bits_per_byte"], flush=True)
        if len({r["initial_parameters_sha256"] for r in rows.values()}) != 1:
            raise RuntimeError("working control initialization drift")
        results.append(dict(config=asdict(cfg), validation_target_sha256=data_sha,
                            historical_bpb=controls, rows=rows))
    if revision() != start:
        raise RuntimeError("checkout changed during experiment")
    write_json(output / "text.json", dict(
        revision=start, environment=env, train_sha256=train_sha, validation_sha256=valid_sha,
        historical_sha256=_file_sha256(HISTORICAL), results=results,
        sources={**sources(), **{n: _file_sha256(ROOT / n) for n in (
            "protected.py", "protected_text.py", "PROTECTED_PROTOCOL.md", "copy_memory.py")}},
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--local-only", action="store_true")
    group.add_argument("--with-copy", action="store_true")
    group.add_argument("--pointer", action="store_true")
    args = parser.parse_args()
    run(args.output, local_only=args.local_only, with_copy=args.with_copy, pointer=args.pointer)

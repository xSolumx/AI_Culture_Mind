"""Run or resume the preregistered two-layer SM75 text cohort."""

from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import torch

from .benchmark_train import TrainingConfig, _file_sha256, _run_one
from .data import random_batch, tiny_shakespeare_bytes

ROOT = Path(__file__).resolve().parent
SEEDS = (2731, 2741, 2749)
DEAD, DECAY, FULL, MAMBA = ARMS = (
    "e6_primitive_dead", "e6_primitive_decay", "e6_primitive_event", "mamba2_official"
)
COUNTS = {DEAD: 807652, DECAY: 807652, FULL: 807652, MAMBA: 808176}


def configuration(seed: int, arm: str) -> TrainingConfig:
    return TrainingConfig(
        steps=1000, batch_size=4, sequence_length=128, validation_batches=32,
        d_model=224 if arm == MAMBA else 204, layers=2, memory_width=8,
        channel_mixer="swiglu", readout_mode="vector", seed=seed,
    )


def batches(config: TrainingConfig, stream: torch.Tensor):
    generator = torch.Generator().manual_seed(config.seed + 10_000)
    return [
        random_batch(stream, batch_size=config.batch_size,
                     sequence_length=config.sequence_length, generator=generator)
        for _ in range(config.validation_batches)
    ]


def revision() -> str:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if git("status", "--porcelain"):
        raise RuntimeError("use a clean checkout and an external output directory")
    return git("rev-parse", "HEAD")


def environment() -> dict:
    if (sys.platform != "linux" or not torch.cuda.is_available()
            or torch.cuda.get_device_capability() != (7, 5)
            or torch.get_default_dtype() != torch.float32):
        raise RuntimeError("Linux CUDA SM75 FP32 is required")
    import mamba_ssm

    return dict(device=torch.cuda.get_device_name(), compute_capability=[7, 5],
                python=platform.python_version(), torch=str(torch.__version__),
                cuda=torch.version.cuda, mamba_ssm=mamba_ssm.__version__)


def sources() -> dict[str, str]:
    names = (
        "lean_quality.py", "LEAN_E6_PROTOCOL.md", "benchmark_train.py", "data.py",
        "action.py", "albert.py", "model.py", "scan.py", "primitive_action.py",
        "primitive_action_cuda.cu", "primitive_action_bindings.cpp",
        "../pure_spin_ssm_v1_2/mamba2_baseline.py",
    )
    return {name: _file_sha256(ROOT / name) for name in names}


def check_cell(cell: dict, meta: dict, config: TrainingConfig, arm: str) -> None:
    row = cell["row"]
    if (cell["metadata"] != meta or cell["config"] != asdict(config)
            or row["name"] != arm or row["parameters"] != COUNTS[arm]
            or row["execution"] != "eager" or row["optimizer"]["name"] != "adamw"):
        raise ValueError("unexpected cell or provenance drift")
    if (not all(math.isfinite(row[key]) for key in (
        "initial_nats_per_byte", "final_bits_per_byte", "maximum_preclip_gradient_norm"
    )) or row["maximum_preclip_gradient_norm"] <= 0):
        raise ValueError("invalid training or validation metrics")
    if _file_sha256(Path(row["checkpoint"])) != row["checkpoint_sha256"]:
        raise ValueError("checkpoint digest mismatch")


def check_pair(rows: list[dict]) -> None:
    if len({r["training_target_sha256"] for r in rows}) != 1:
        raise ValueError("training targets differ")
    if len({r["initial_parameters_sha256"] for r in rows if r["name"] != MAMBA}) > 1:
        raise ValueError("local initializations differ")


def write_json(path: Path, data: dict) -> None:
    payload = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as handle:
        handle.write(payload)


def run(output: Path) -> None:
    train, train_sha = tiny_shakespeare_bytes("train", offline=True)
    valid, valid_sha = tiny_shakespeare_bytes("validation", offline=True)
    meta = dict(revision=revision(), environment=environment(), sources=sources(),
                train_sha256=train_sha, validation_sha256=valid_sha)
    output.mkdir(parents=True, exist_ok=True)
    for i, seed in enumerate(SEEDS):
        validation = batches(configuration(seed, FULL), valid)
        previous = []
        for arm in ARMS[i:] + ARMS[:i]:
            config = configuration(seed, arm)
            path = output / f"{seed}_{arm}.json"
            if path.exists():
                cell = json.loads(path.read_text(encoding="utf-8"))
            else:
                print(f"Training {seed} {arm}", flush=True)
                if (output / f"{arm}_seed{seed}.pt").exists():
                    raise FileExistsError("unpaired checkpoint in output directory")
                row = _run_one(arm, config, train, validation, torch.device("cuda"),
                               "eager", output)
                cell = dict(metadata=meta, config=asdict(config), row=row)
                if revision() != meta["revision"] or sources() != meta["sources"]:
                    raise RuntimeError("source drift during run")
                write_json(path, cell)
            check_cell(cell, meta, config, arm)
            previous.append(cell["row"])
            check_pair(previous)
            print(seed, arm, cell["row"]["final_bits_per_byte"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output.resolve())

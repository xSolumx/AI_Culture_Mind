"""Train on the identical Shakespeare targets and validate. No test access."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from pure_f4_delta_ssm_v1_3.benchmark_train import _file_sha256, _seed_all
from pure_f4_delta_ssm_v1_3.data import tiny_shakespeare_bytes
from pure_f4_delta_ssm_v1_3.lean_quality import environment, write_json
from pure_f4_delta_ssm_v1_3.trefoil_train import restore, score
from torch.nn import functional as F

from .model import RecurrentLM

HERE = Path(__file__).parent
SEEDS = (3109, 3119, 3137)


def sources():
    return {
        p: hashlib.sha256((HERE / p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for p in ("train.py", "model.py", "PROTOCOL.md")
    }


def load(folder, seed, device="cuda"):
    path = folder / f"hybrid_{seed}.pt"
    row = json.loads(path.with_suffix(".json").read_text())
    if (
        row["seed"] != seed
        or _file_sha256(path) != row["checkpoint_sha256"]
        or row["sources"]["model.py"] != sources()["model.py"]
    ):
        raise ValueError("inconsistent checkpoint or model code")
    model = RecurrentLM(**row["config"])
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device).eval(), row


def train(base, output, seed, *, direct, attention, dropout, lr, steps):
    folder = base / "cohort"
    env = environment()
    source = sources()
    path = output / f"hybrid_{seed}.pt"
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(path)
    ref = json.loads((folder / f"student_{seed}.json").read_text())
    train_set, train_sha = tiny_shakespeare_bytes("train", offline=True)
    valid, val_sha = tiny_shakespeare_bytes("validation", offline=True)
    generator = torch.Generator().manual_seed(seed)
    starts = torch.randint(len(train_set) - 256, (steps, 8), generator=generator)
    batches = train_set[starts[:, :, None] + torch.arange(257)]
    sha = hashlib.sha256(batches[:, :, 1:].contiguous().numpy().tobytes()).hexdigest()
    teacher_hash = _file_sha256(folder / f"independent_{seed}.pt")
    if (
        train_sha != ref["train_sha256"]
        or val_sha != ref["validation_sha256"]
        or (steps == 3000 and sha != ref["training_target_sha256"])
        or teacher_hash != ref["teacher_sha256"]
    ):
        raise ValueError("unpaired input or teacher")
    batches = batches.cuda()
    teacher = (
        None if direct else restore(folder, "independent", seed).requires_grad_(False)
    )
    _seed_all(seed)
    config = {"dropout": dropout, "attention": attention}
    model = RecurrentLM(**config).cuda()
    opt = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0.01, fused=True
    )
    count = sum(p.numel() for p in model.parameters())
    print("train", seed, str(output), config, count, flush=True)
    curve = []
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for step, data in enumerate(batches, 1):
        factor = (
            step / 120
            if step <= 120
            else 0.55 + 0.45 * math.cos(math.pi * (step - 120) / (steps - 120))
        )
        opt.param_groups[0]["lr"] = lr * factor
        opt.zero_grad(set_to_none=True)
        x, y = data[:, :-1].contiguous(), data[:, 1:].flatten()
        z = model(x)["logits"].flatten(0, 1)
        hard = F.cross_entropy(z, y)
        loss = hard
        if teacher is not None:
            targets = (teacher(x)["logits"].flatten(0, 1) / 1.5).softmax(-1)
            loss = 0.65 * hard + 0.35 * 1.5**2 * F.cross_entropy(z / 1.5, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 500 == 0 or step == steps:
            metric = score(model, valid)
            model.train()
            if metric["target_sha256"] != ref["validation"]["target_sha256"]:
                raise ValueError("unpaired validation")
            tick = {
                "step": step,
                "training_bpb": float(hard.detach()) / math.log(2),
                "validation_bpb": metric["bpb"][0],
                "seconds": time.perf_counter() - start,
            }
            print(tick, flush=True)
            curve.append(tick)
    if sources() != source:
        raise RuntimeError("source drift")
    with path.open("xb") as f:
        torch.save(model.state_dict(), f)
    row = {
        "seed": seed,
        "steps": steps,
        "parameters": count,
        "tokens": steps * 2048,
        "environment": env,
        "config": config,
        "optimizer": "AdamW",
        "lr": lr,
        "curve": curve,
        "validation": metric,
        "peak_bytes": torch.cuda.max_memory_allocated(),
        "sources": source,
        "training_target_sha256": sha,
        "train_sha256": train_sha,
        "validation_sha256": val_sha,
        "teacher_sha256": None if direct else teacher_hash,
        "checkpoint_sha256": _file_sha256(path),
    }
    write_json(path.with_suffix(".json"), row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=[3109])
    p.add_argument("--direct", action="store_true")
    p.add_argument("--without-attention", action="store_true")
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--lr", type=float, default=0.0035)
    p.add_argument("--steps", type=int, default=3000)
    a = p.parse_args()
    for seed in a.seeds:
        train(
            a.base,
            a.output,
            seed,
            direct=a.direct,
            attention=not a.without_attention,
            dropout=a.dropout,
            lr=a.lr,
            steps=a.steps,
        )

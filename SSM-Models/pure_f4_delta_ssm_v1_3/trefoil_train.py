"""Shakespeare-only training and validation. Test evaluation lives in a separate command."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F

from .benchmark_train import _file_sha256, _seed_all
from .data import tiny_shakespeare_bytes
from .lean_quality import environment, revision, write_json
from .model import parameter_count
from .trefoil import Config, OfficialSISO, Trefoil, objective

ARMS = ("single", "trefoil", "future", "mamba3", "independent", "duet", "student")
BATCH, LENGTH = 8, 256


def make(arm):
    if arm == "mamba3":
        return OfficialSISO()
    if arm == "independent":
        return Trefoil(Config(width=144, hidden=416, independent=True, predictive=True))
    if arm in ("duet", "student"):
        return Trefoil(Config(width=192, hidden=392, passes=2, independent=True, predictive=True))
    if arm not in ARMS:
        raise ValueError(arm)
    return Trefoil(Config(passes=1 if arm == "single" else 3, predictive=arm == "future"))


def restore(root, arm, seed):
    path = root / f"{arm}_{seed}.pt"
    report = json.loads(path.with_suffix(".json").read_text())
    if report["checkpoint_sha256"] != _file_sha256(path):
        raise RuntimeError("checkpoint digest mismatch")
    data = torch.load(path, map_location="cpu", weights_only=True)
    if (data["arm"], data["seed"]) != (arm, seed):
        raise RuntimeError("wrong checkpoint")
    model = make(arm)
    model.load_state_dict(data["state_dict"], strict=True)
    return model.cuda().eval()


@torch.inference_mode()
def score(model, stream, length=LENGTH):
    model.eval()
    windows = stream.unfold(0, length + 1, length)
    digest = hashlib.sha256(windows[:, 1:].contiguous().numpy().tobytes()).hexdigest()
    totals = None
    for data in windows.split(BATCH):
        # Pad the last batch with duplicate inputs and exclude them from scoring.
        count = len(data)
        data = torch.cat((data, data[:1].expand(BATCH - count, -1))).cuda()
        x, y = data[:, :-1].contiguous(), data[:count, 1:]
        logits = model(x, all_exits=True)["exits"] if isinstance(model, Trefoil) else [model(x)["logits"]]
        losses = torch.stack([F.cross_entropy(z[:count].flatten(0, 1), y.flatten(), reduction="sum")
                              for z in logits]).double()
        totals = losses if totals is None else totals + losses
    n = length * len(windows)
    return dict(length=length, targets=n, target_sha256=digest,
                bpb=(totals / (n * math.log(2))).tolist())


def fit(arm, seed, steps, output, *, teacher_root=None, teacher_arm="independent"):
    from hybrid_memory_v1_4.optimizers import HarmonicMuonAdamW
    start, env = revision(), environment()
    train, sha = tiny_shakespeare_bytes("train", offline=True)
    valid, valsha = tiny_shakespeare_bytes("validation", offline=True)
    path = output / f"{arm}_{seed}.pt"
    output.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(path)
    if teacher_root is not None and arm not in ("mamba3", "student"):
        raise ValueError("external teacher directory requires a distillation arm")
    if arm == "student" and teacher_root is None:
        teacher_root = output
    teacher = (restore(teacher_root, teacher_arm, seed).requires_grad_(False)
               if teacher_root is not None else None)
    _seed_all(seed)
    model = make(arm).cuda()
    opt = HarmonicMuonAdamW(model, lr=0.003, weight_decay=0.01)
    g = torch.Generator().manual_seed(seed)
    starts = torch.randint(len(train) - LENGTH, (steps, BATCH), generator=g)
    indexes = starts[:, :, None] + torch.arange(LENGTH + 1)
    data = train[indexes]
    digest = hashlib.sha256(data[:, :, 1:].contiguous().numpy().tobytes()).hexdigest()
    data = data.cuda()
    def loss_at(batch):
        x, y = batch[:, :-1].contiguous(), batch[:, 1:]
        if isinstance(model, Trefoil):
            result = model(x, all_exits=True)
            loss = objective(result, y, model)
        else:
            result = model(x)
            loss = F.cross_entropy(result["logits"].flatten(0, 1), y.flatten())
        if teacher is None:
            return loss
        targets = (teacher(x)["logits"] / 1.5).softmax(-1)
        soft = F.cross_entropy((result["logits"] / 1.5).flatten(0, 1), targets.flatten(0, 1))
        return 0.65 * loss + 0.35 * 1.5**2 * soft
    print("Warmup", arm, seed, parameter_count(model), flush=True)
    loss_at(data[0]).backward()
    for name, p in model.named_parameters():
        if p.grad is None or not p.grad.isfinite().all():
            raise RuntimeError("missing or nonfinite gradient: " + name)
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    losses = {}
    for step in range(1, steps + 1):
        factor = (step / 120 if step <= 120 else
                  0.55 + 0.45 * math.cos(math.pi * (step - 120) / (steps - 120)))
        for group in opt.param_groups:
            group["lr"] = 0.003 * factor
        opt.zero_grad(set_to_none=True)
        loss = loss_at(data[step - 1])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 500 == 0 or step == steps:
            losses[step] = float(loss.detach())
            print(arm, seed, step, losses[step], round(time.perf_counter()-t0, 2), flush=True)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated()
    validation = score(model, valid)
    if revision() != start:
        raise RuntimeError("checkout drift")
    with path.open("xb") as handle:
        torch.save(dict(state_dict=model.state_dict(), arm=arm, seed=seed), handle)
    report = dict(arm=arm, seed=seed, revision=start, environment=env, steps=steps, parameters=parameter_count(model),
                  cfg=asdict(model.cfg) if isinstance(model, Trefoil) else dict(d_model=192, d_state=64,
                      layers=3, headdim=32, is_mimo=False, chunk_size=64),
                  seconds=seconds, peak_bytes=peak, losses=losses, validation=validation,
                  tokens=steps*BATCH*LENGTH, training_target_sha256=digest, train_sha256=sha,
                  validation_sha256=valsha, checkpoint_sha256=_file_sha256(path), optimizer=type(opt).__name__)
    if teacher is not None:
        report["teacher_sha256"] = _file_sha256(teacher_root / f"{teacher_arm}_{seed}.pt")
    write_json(path.with_suffix(".json"), report)
    print(arm, validation, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--seed", type=int, default=3109)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--teacher-root", type=Path, help="paired teacher directory")
    parser.add_argument("--teacher-arm", choices=("independent", "future"), default="independent")
    args = parser.parse_args()
    for arm in args.arms:
        fit(arm, args.seed, args.steps, args.output, teacher_root=args.teacher_root,
            teacher_arm=args.teacher_arm)

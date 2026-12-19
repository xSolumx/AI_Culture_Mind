"""Matched counterfactuals using the frozen recurrent checkpoint and original schedule."""

import json
import math
import sys
import time
from pathlib import Path
from typing import NamedTuple

import torch
from pure_f4_delta_ssm_v1_3.benchmark_train import _file_sha256, _seed_all
from pure_f4_delta_ssm_v1_3.lean_quality import environment, write_json
from torch.nn import functional as F

from ...train import SEEDS
from ..memory import capture
from ..plan.model import SPAN, WINDOW, Planner, contexts
from ..plan.train import Bank, fit, load_planner, tiny
from ..train import digest, model_pair
from .read import Read

PLAN = Path(__file__).resolve().parent.parent / "plan" / "artifacts"


class Data(NamedTuple):
    h: torch.Tensor
    base: torch.Tensor
    y: torch.Tensor
    keys: torch.Tensor
    values: torch.Tensor


@torch.no_grad()
def prepare(model, rows):
    prefix = torch.tensor([list(r[0]) for r in rows], device="cuda")
    y = torch.tensor(
        [list(b[:SPAN]) + [-100] * max(0, SPAN - len(b)) for _, b, _ in rows],
        device="cuda",
    )
    ids = torch.cat((prefix, y.clamp_min(0)), dim=1)
    h = torch.empty(len(rows), SPAN, 192, device="cuda")
    keys = h.new_empty(len(rows), WINDOW - 1, 192)
    base = h.new_empty(len(rows), SPAN, 256)
    for start in range(0, len(rows), 12):
        sl = slice(start, start + 12)
        with capture(model) as buf:
            base[sl] = model(ids[sl, :-1])["logits"][:, WINDOW - 1 :]
        keys[sl] = buf[0][:, : WINDOW - 1]
        h[sl] = buf[0][:, WINDOW - 1 :]
    return Data(h, base, y, keys, prefix[:, 1:])


def empty(d):
    return Bank(
        d.h.new_zeros(len(d.h), 4, 69), d.h.new_zeros(len(d.h), 64), d.h, d.base, d.y
    )


def loss(model, data, idx, adaptive, reduction):
    h, base, y, keys, vals = (x[idx] for x in data)
    logits = base + model(h, keys, vals, adaptive=adaptive)
    return F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction=reduction)


@torch.no_grad()
def validate(model, data, adaptive):
    model.eval()
    return (
        sum(
            float(loss(model, data, slice(i, i + 32), adaptive, "sum"))
            for i in range(0, len(data.y), 32)
        )
        / int((data.y >= 0).sum())
        / math.log(2)
    )


def fit_read(train, valid, seed, schedule, adaptive):
    _seed_all(seed + 408)
    model = Read().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.025)
    curve = []
    for i, idx in enumerate(schedule):
        model.train()
        opt.param_groups[0]["lr"] = 0.002 * (
            0.55 + 0.45 * math.cos(math.pi * i / len(schedule))
        )
        opt.zero_grad(set_to_none=True)
        obj = loss(model, train, idx, adaptive, "mean")
        obj.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if (i + 1) % 100 == 0:
            curve.append({"step": i + 1, "bpb": validate(model, valid, adaptive)})
    return model, curve


def run(root, plans, out, seed):
    out.mkdir(exist_ok=True, parents=True)
    report = json.loads((PLAN / f"train_{seed}.json").read_text())
    if any(
        (out / f"{name}_{seed}.pt").exists()
        for name in ("constant", "fixed", "adaptive", "mean")
    ):
        raise FileExistsError("fresh directory required")
    base, _, meta = model_pair(root, seed)
    tr, sha = tiny("train")
    va, vsha = tiny("validation")
    schedule = torch.randint(
        len(tr), (600, 64), generator=torch.Generator().manual_seed(53400 + seed)
    ).cuda()
    if (meta["checkpoint_sha256"], sha, vsha, digest(schedule)) != tuple(
        report[k]
        for k in ("parent", "train_sha256", "validation_sha256", "schedule_sha256")
    ):
        raise ValueError("parent, corpus or training batches changed")
    if _file_sha256(plans / f"jepa3_{seed}.pt") != report["arms"]["jepa3"]["sha256"]:
        raise ValueError("planner mismatch")
    net, stats = load_planner(plans, seed, "jepa3")
    result = {
        k: report[k]
        for k in (
            "parent",
            "train_sha256",
            "validation_sha256",
            "schedule_sha256",
            "seed",
            "train_turns",
            "valid_turns",
            "steps",
        )
    }
    result.update(environment=environment(), arms={})
    torch.cuda.reset_peak_memory_stats()
    print("mean", seed, flush=True)
    with torch.no_grad():
        z = net(contexts(base, [p for p, _, _ in tr], stats), 3).mean(0)
        path = out / f"mean_{seed}.pt"
        torch.save(z.cpu(), path)
        result["mean"] = {"sha256": _file_sha256(path), "norm": float(z.norm())}
    torch.cuda.empty_cache()
    print("prefix cache", seed, flush=True)
    train = prepare(base, tr)
    valid = prepare(base, va)
    for name in ("constant", "fixed", "adaptive"):
        tick = time.perf_counter()
        if name == "constant":
            m, curve = fit(empty(train), empty(valid), seed, schedule, "byte3")
            curve = [{"step": c["step"], "bpb": c["bpb"]} for c in curve]
        else:
            m, curve = fit_read(train, valid, seed, schedule, name == "adaptive")
        path = out / f"{name}_{seed}.pt"
        torch.save(m.state_dict(), path)
        result["arms"][name] = {
            "curve": curve,
            "sha256": _file_sha256(path),
            "params": sum(p.numel() for p in m.parameters()),
            "seconds": time.perf_counter() - tick,
        }
        print(seed, name, curve[-1], flush=True)
    result["peak_allocated"] = torch.cuda.max_memory_allocated()
    write_json(out / f"fit_{seed}.json", result)


def load(out, seed):
    record = json.loads((out / f"fit_{seed}.json").read_text())
    reference = json.loads((PLAN / f"train_{seed}.json").read_text())
    if any(
        record[k] != reference[k]
        for k in ("parent", "seed", "schedule_sha256", "train_sha256")
    ):
        raise ValueError("report mismatch")
    result = {}
    for name, meta in {**record["arms"], "mean": record["mean"]}.items():
        path = out / f"{name}_{seed}.pt"
        if _file_sha256(path) != meta["sha256"]:
            raise ValueError(name)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if name == "mean":
            result[name] = saved.cuda()
        else:
            net = Planner() if name == "constant" else Read()
            net.load_state_dict(saved)
            result[name] = net.cuda().eval()
    return result


if __name__ == "__main__":
    for seed in SEEDS:
        run(*map(Path, sys.argv[1:4]), seed)

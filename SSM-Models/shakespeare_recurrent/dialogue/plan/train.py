"""Matched full-turn experiments, with no test or outside play access."""

import argparse
import json
import math
import time
from pathlib import Path
from typing import NamedTuple

import torch
from pure_f4_delta_ssm_v1_3.benchmark_train import _file_sha256, _seed_all
from pure_f4_delta_ssm_v1_3.data import tiny_shakespeare_bytes
from pure_f4_delta_ssm_v1_3.lean_quality import environment, write_json
from torch.nn import functional as F

from ...train import SEEDS
from ..memory import capture
from ..train import digest, model_pair
from .model import (
    ARMS,
    SPAN,
    WINDOW,
    Planner,
    basis,
    contexts,
    examples,
    pooled,
    transform,
)

HERE = Path(__file__).resolve().parent


class Bank(NamedTuple):
    context: torch.Tensor
    target: torch.Tensor
    h: torch.Tensor
    base: torch.Tensor
    y: torch.Tensor


def tiny(split):
    ids, sha = tiny_shakespeare_bytes(split, offline=True)
    return examples(bytes(ids.tolist())), sha


@torch.no_grad()
def prepare(model, turns, stats=None):
    prefixes, bodies, _ = zip(*turns, strict=True)
    whole = pooled(model, bodies)
    print("targets", len(bodies), torch.cuda.max_memory_reserved() // 2**20, flush=True)
    stats = basis(whole) if stats is None else stats
    targets = transform(whole, stats)
    x = contexts(model, prefixes, stats)
    print("contexts", len(x), torch.cuda.max_memory_reserved() // 2**20, flush=True)
    torch.cuda.empty_cache()
    y = torch.tensor(
        [list(b[:SPAN]) + [-100] * max(0, SPAN - len(b)) for b in bodies], device="cuda"
    )
    ids = torch.cat(
        (torch.tensor([list(p) for p in prefixes], device="cuda"), y.clamp_min(0)), 1
    )
    h = targets.new_empty(len(turns), SPAN, 192)
    base = targets.new_empty(len(turns), SPAN, 256)
    for i, batch in enumerate(ids.split(12)):
        sl = slice(i * 12, i * 12 + len(batch))
        with capture(model) as buf:
            base[sl] = model(batch[:, :-1])["logits"][:, WINDOW - 1 :]
        h[sl] = buf[0][:, WINDOW - 1 :]
        if i % 100 == 0:
            print("base", i, torch.cuda.max_memory_reserved() // 2**20, flush=True)
    return Bank(x, targets, h, base, y), stats


@torch.no_grad()
def validation(net, depth, bank):
    net.eval()
    x, t, h, b, y = bank
    p = net(x, depth)

    def score(z):
        return float(F.cross_entropy(z.flatten(0, 1), y.flatten())) / math.log(2)

    cos = (p * t).sum(1)
    neg = (p.roll(1, 0) * t).sum(1)
    return {
        "bare": score(b),
        "bpb": score(b + net.residual(h, p)),
        "rolled": score(b + net.residual(h, p.roll(1, 0))),
        "cos": float(cos.mean()),
        "wrong_cos": float(neg.mean()),
        "spread": float((p - p.mean(0)).square().sum(-1).mean()),
    }


def fit(train, valid, seed, schedule, arm):
    depth, weight = ARMS[arm]
    _seed_all(seed + 408)
    net = Planner().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.025)
    curve = []
    for i, idx in enumerate(schedule):
        net.train()
        x, t, h, base, y = (v[idx] for v in train)
        p = net(x, depth)
        lp = base + net.residual(h, p)
        loss = F.cross_entropy(lp.flatten(0, 1), y.flatten()) + weight * (
            1 - (p * t).sum(1).mean()
        )
        opt.param_groups[0]["lr"] = 0.002 * (
            0.55 + 0.45 * math.cos(math.pi * i / len(schedule))
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if (i + 1) % 100 == 0 or i == len(schedule) - 1:
            curve.append({"step": i + 1, **validation(net, depth, valid)})
    return net, curve


def load_planner(folder, seed, arm):
    name = f"{arm}_{seed}"
    path = folder / (name + ".pt")
    record = json.loads((folder / f"train_{seed}.json").read_text())
    if record["seed"] != seed or _file_sha256(path) != record["arms"][arm]["sha256"]:
        raise ValueError("wrong planner weights")
    model = Planner()
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["net"])
    stats = tuple(v.cuda() for v in payload["basis"])
    return model.cuda().eval(), stats


def run(root, out, seed, steps):
    env = environment()
    out.mkdir(exist_ok=True, parents=True)
    if any((out / f"{arm}_{seed}.pt").exists() for arm in ARMS):
        raise FileExistsError("choose a fresh output path")
    model, _, meta = model_pair(root, seed)
    tr, tsha = tiny("train")
    va, vsha = tiny("validation")
    if meta["train_sha256"] != tsha or meta["validation_sha256"] != vsha:
        raise ValueError("wrong corpus")
    print("caching", seed, len(tr), len(va), flush=True)
    train, stats = prepare(model, tr)
    valid, _ = prepare(model, va, stats)
    schedule = torch.randint(
        len(tr), (steps, 64), generator=torch.Generator().manual_seed(53400 + seed)
    ).cuda()
    record = {
        "seed": seed,
        "environment": env,
        "train_sha256": tsha,
        "validation_sha256": vsha,
        "parent": meta["checkpoint_sha256"],
        "schedule_sha256": digest(schedule),
        "steps": steps,
        "train_turns": len(tr),
        "valid_turns": len(va),
        "train_bytes": sum(len(t[1]) for t in tr),
        "train_scored": int((train.y >= 0).sum()),
        "valid_scored": int((valid.y >= 0).sum()),
        "arms": {},
    }
    for arm in ARMS:
        start = time.perf_counter()
        net, curve = fit(train, valid, seed, schedule, arm)
        path = out / f"{arm}_{seed}.pt"
        with path.open("xb") as f:
            torch.save({"net": net.state_dict(), "basis": stats}, f)
        record["arms"][arm] = {
            "sha256": _file_sha256(path),
            "curve": curve,
            "seconds": time.perf_counter() - start,
            "params": sum(p.numel() for p in net.parameters()),
        }
        print(seed, arm, curve[-1], flush=True)
    write_json(out / f"train_{seed}.json", record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    for seed in args.seeds:
        run(args.root, args.out, seed, args.steps)

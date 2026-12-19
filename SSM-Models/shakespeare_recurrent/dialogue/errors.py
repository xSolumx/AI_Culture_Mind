"""Learn a similarity kernel for the prediction errors of earlier positions."""

import argparse
import math
import time
from pathlib import Path

import torch
from pure_f4_delta_ssm_v1_3.benchmark_train import _file_sha256, _seed_all
from pure_f4_delta_ssm_v1_3.data import tiny_shakespeare_bytes
from pure_f4_delta_ssm_v1_3.lean_quality import environment, write_json
from torch import nn
from torch.nn import functional as F

from ..train import SEEDS
from .memory import DIM, WINDOW
from .train import bank, digest, load_key, model_pair


class ErrorMemory(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(192, DIM, bias=False)
        nn.init.orthogonal_(self.project.weight)
        self.weights = nn.Parameter(torch.tensor([6.0, 0.35, 0.4]))

    def keys(self, h):
        return F.normalize(self.project(h), dim=-1)

    def update(self, keys, errors, ids, idx, mode="all"):
        batch = torch.arange(len(ids), device=ids.device)[:, None]
        d = idx[:, :, None] - torch.arange(ids.shape[1], device=ids.device)
        valid = (d > 0) & (d <= WINDOW)
        if mode == "same":
            valid = valid & (ids[batch, idx][:, :, None] == ids[:, None, :])
        elif mode != "all":
            raise ValueError(mode)
        similarity = keys[batch, idx] @ keys.transpose(-1, -2)
        scale, decay, gain = self.weights.unbind()
        log_weight = (
            scale * (similarity - 1) - decay * d.clamp_min(1).float().log() + gain
        )
        correction = log_weight.masked_fill(~valid, -torch.inf).exp() @ errors
        return 4 * torch.tanh(correction / 4)

    def read(self, h, ids, base, mode="all", start=0):
        values = F.pad(ids[:, 1:], (0, 1))
        residual = -base.exp()
        residual.scatter_add_(2, values[..., None], torch.ones_like(residual[:, :, :1]))
        keys = self.keys(h)
        parts = []
        for i in range(start, ids.shape[1], 256):
            idx = torch.arange(i, min(i + 256, ids.shape[1]), device=ids.device).expand(
                len(ids), -1
            )
            parts.append(self.update(keys, residual, ids, idx, mode))
        return (base[:, start:] + torch.cat(parts, 1)).log_softmax(-1)


def run(root, folder, seed, steps=900):
    env = environment()
    path = folder / f"error_{seed}.pt"
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(path)
    train, sha = tiny_shakespeare_bytes("train", offline=True)
    model, policy, _ = model_pair(root, seed)
    key, r = load_key(folder, seed)
    rng = torch.Generator().manual_seed(74000 + seed)
    starts = torch.randint(len(train) - 2048, (224,), generator=rng)
    sample = train[starts[:, None] + torch.arange(2049)]
    rows = torch.randint(224, (steps, 4), generator=rng)
    queries = torch.randint(2048, (steps, 4, 128), generator=rng)
    if (
        digest(sample) + digest(rows) + digest(queries) != r["schedule_sha256"]
        or sha != r["train_sha256"]
    ):
        raise ValueError("unpaired data")
    rows, queries = rows.cuda(), queries.cuda()
    h, x, y, surprise, base = bank(model, policy, sample.flatten())
    with torch.no_grad():
        for i in range(0, len(h), 4):
            sl = slice(i, i + 4)
            # read() only needs log probabilities of actual observed successors.
            observed = -surprise[sl, :, None].expand(-1, -1, 256)
            base[sl] = key.read(h[sl], x[sl], observed, base[sl])
        errors = -base.exp()
        errors.scatter_add_(2, y[..., None], torch.ones_like(errors[:, :, :1]))
    _seed_all(seed)
    m = ErrorMemory().cuda()
    opt = torch.optim.AdamW(
        [
            {"params": m.project.parameters(), "lr": 0.002},
            {"params": [m.weights], "lr": 0.01},
        ],
        weight_decay=0.001,
    )
    start = time.perf_counter()
    print("fitting errors", seed, flush=True)
    curve = []
    for i, (ridx, idx) in enumerate(zip(rows, queries, strict=True)):
        factor = 0.55 + 0.45 * math.cos(math.pi * i / steps)
        opt.param_groups[0]["lr"] = 0.002 * factor
        opt.param_groups[1]["lr"] = 0.01 * factor
        z = base[ridx[:, None], idx]
        target = y[ridx[:, None], idx]
        opt.zero_grad(set_to_none=True)
        diff = m.update(m.keys(h[ridx]), errors[ridx], x[ridx], idx)
        loss = F.cross_entropy((z + diff).flatten(0, 1), target.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if (i + 1) % 300 == 0:
            curve.append(
                [
                    i + 1,
                    float(F.nll_loss(z.flatten(0, 1), target.flatten()) - loss.detach())
                    / math.log(2),
                ]
            )
            print(curve[-1], m.weights.tolist(), flush=True)
    with path.open("xb") as f:
        torch.save(m.state_dict(), f)
    write_json(
        path.with_suffix(".json"),
        {
            "seed": seed,
            "kind": "error",
            "parent_sha256": r["checkpoint_sha256"],
            "checkpoint_sha256": _file_sha256(path),
            "weights": m.weights.tolist(),
            "environment": env,
            "train_sha256": sha,
            "schedule_sha256": r["schedule_sha256"],
            "seconds": time.perf_counter() - start,
            "curve": curve,
            "steps": steps,
            "trainable": sum(p.numel() for p in m.parameters()),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    a = p.parse_args()
    for seed in a.seeds:
        run(a.root, a.folder, seed)

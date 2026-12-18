"""Shakespeare-only copy calibration for frozen Duet on SM75."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from pure_f4_delta_ssm_v1_3.data import tiny_shakespeare_bytes
from pure_f4_delta_ssm_v1_3.dynamic_keys import discover
from pure_f4_delta_ssm_v1_3.trefoil_keys import load_policy, windows
from pure_f4_delta_ssm_v1_3.trefoil_train import restore
from torch import nn

from .cohort import digest, environment
from .model import AddressModel

ARMS = ("shift", "bytes", "vector", "spin")


def contexts(x, distance):
    """Return both preceding contexts as [B, T, 6, 2, 4], padded by 256."""
    b, t = x.shape
    end = torch.arange(t, device=x.device)[:, None] - torch.arange(
        1, 7, device=x.device
    )
    prev = end - distance
    valid = (distance > 0) & (prev >= 3)
    loc = torch.stack([end.expand_as(prev), prev], -1)
    starts = (loc[..., None] + torch.arange(-3, 1, device=x.device)).clamp_min(0)
    result = x.gather(1, starts.reshape(b, -1)).reshape(*loc.shape, 4)
    return result.masked_fill(~valid[..., None, None], 256)


@torch.no_grad()
def bank(model, policy, batches):
    all_rows = []
    for x, y in batches:
        x, y = x.cuda(), y.cuda()
        logits = model(x)["logits"]
        m = discover(x, alternatives=True)[0]
        weights = policy.weights(policy.features(logits, m))
        target = logits.log_softmax(-1).gather(-1, y[..., None])
        correct = m.alternatives[..., 0] == y[..., None]
        ctx = contexts(x, m.alternatives[..., 1])
        # -inf denotes a copy that cannot produce this target.
        support = torch.cat(
            [
                target,
                torch.zeros_like(weights[..., 1:]).masked_fill(~correct, -torch.inf),
            ],
            -1,
        )
        all_rows.append([v.flatten(0, 1) for v in (weights, support, ctx)])
    return tuple(torch.cat(rows) for rows in zip(*all_rows, strict=True))


class Adjustment(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(6))
        self.arm = arm
        if arm != "shift":
            self.scale = nn.Parameter(torch.zeros(6))
        if arm in ("vector", "spin"):
            self.address = AddressModel(256, arm)
            self.address.cut.requires_grad_(False)

    def forward(self, ctx):
        if self.arm == "shift":
            return self.bias
        if self.arm == "bytes":
            sims = (ctx[:, :, 0] == ctx[:, :, 1]).float().mean(-1)
        else:
            states = self.address.encode(ctx)
            sims = (states[:, :, 0] * states[:, :, 1]).sum(-1)
        return self.bias + self.scale * sims.masked_fill(ctx[:, :, 0, 0] == 256, 0)


def nll(head, weights, support, ctx):
    if head is not None:
        weights = torch.cat(
            [weights[:, :1], weights[:, 1:] + head(ctx)], 1
        ).log_softmax(-1)
    return -(weights + support).logsumexp(-1)


@torch.no_grad()
def score(head, inputs):
    parts = zip(*(v.split(512) for v in inputs), strict=True)
    losses = torch.cat([nll(head, *part) for part in parts])
    if not losses.isfinite().all():
        raise FloatingPointError("nonfinite prediction")
    return float(losses.double().mean() / math.log(2))


def fit(arm, seed, train, indices):
    torch.manual_seed(seed)
    head = Adjustment(arm).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=0.012, weight_decay=0)
    for idx in indices:
        opt.zero_grad(set_to_none=True)
        loss = nll(head, *(v[idx] for v in train)).mean()
        loss.backward()
        opt.step()
    return head.eval()


def run(root, output):
    train, th = tiny_shakespeare_bytes("train", offline=True)
    valid, vh = tiny_shakespeare_bytes("validation", offline=True)
    meta = json.loads((root / "copy.json").read_text())
    if th != meta["train_sha256"] or vh != meta["validation_sha256"]:
        raise ValueError("changed data")
    result = {
        "environment": environment(),
        "protocol": digest(Path(__file__).with_name("SHAKESPEARE_PROTOCOL.md")),
        "train": th,
        "validation": vh,
        "rows": [],
    }
    output.parent.mkdir(exist_ok=True)
    checkpoint_dir = output.with_suffix(".weights")
    checkpoint_dir.mkdir()
    for seed in (3109, 3119, 3137):
        model = restore(root / "cohort", "student", seed).requires_grad_(False)
        policy = load_policy(root, "student", seed).requires_grad_(False)
        calibration = meta["results"][f"student_{seed}"]
        gen = torch.Generator().manual_seed(seed + 31000)
        starts = torch.randint(len(train) - 256, (384,), generator=gen)
        xy = train[starts[:, None] + torch.arange(257)]
        training = bank(model, policy, [(w[:, :-1], w[:, 1:]) for w in xy.split(8)])
        indices = torch.randint(len(training[0]), (400, 256), generator=gen).cuda()
        heldout = {n: bank(model, policy, windows(valid, n)) for n in (256, 4096)}
        for arm in ("original", *ARMS):
            head = None if arm == "original" else fit(arm, seed, training, indices)
            scores = {n: score(head, bank_) for n, bank_ in heldout.items()}
            if head is None and any(
                abs(b - calibration["validation"][str(n)]["integrated_bpb"]) > 2e-5
                for n, b in scores.items()
            ):
                raise ValueError("frozen baseline replay diverged")
            record = {
                "seed": seed,
                "arm": arm,
                "bpb": scores,
                "targets": {n: len(v[0]) for n, v in heldout.items()},
                "base_sha256": calibration["base_sha256"],
                "policy_sha256": calibration["policy_sha256"],
            }
            if head is not None:
                import hashlib

                path = checkpoint_dir / f"{arm}_{seed}.pt"
                torch.save(head.state_dict(), path)
                record["checkpoint_sha256"] = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
                record["bias"] = head.bias.tolist()
                if arm != "shift":
                    record["scale"] = head.scale.tolist()
            print(seed, arm, scores, flush=True)
            result["rows"].append(record)
    with output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.root, args.output)

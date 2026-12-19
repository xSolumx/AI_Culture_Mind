"""Fit compact learned retrieval on cached training-only causal features."""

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

from ..evaluate import policy_for
from ..train import SEEDS, load
from .memory import KeyMemory, encode

HERE = Path(__file__).parent


def digest(data):
    return hashlib.sha256(
        data.detach().cpu().contiguous().numpy().tobytes()
    ).hexdigest()


def model_pair(root, seed):
    model, row = load(root / "extended", seed)
    policy = policy_for(None, root, "extended", seed)
    check = json.loads((HERE.parent / "artifacts/quality.json").read_text())["rows"][
        f"extended_{seed}"
    ]
    if (
        row["checkpoint_sha256"] != check["training"]["checkpoint_sha256"]
        or _file_sha256(root / "extended" / f"policy_{seed}.pt")
        != check["policy"]["policy_sha256"]
    ):
        raise ValueError("unexpected starting weights")
    return model.requires_grad_(False), policy.requires_grad_(False), row


def load_key(folder, seed, kind="learned"):
    path = folder / f"{kind}_{seed}.pt"
    row = json.loads(path.with_suffix(".json").read_text())
    if (
        row["checkpoint_sha256"] != _file_sha256(path)
        or row["kind"] != kind
        or row["seed"] != seed
    ):
        raise ValueError("wrong key checkpoint")
    if kind == "error":
        from .errors import ErrorMemory

        key = ErrorMemory()
        if row["parent_sha256"] != _file_sha256(folder / f"learned_{seed}.pt"):
            raise ValueError("wrong pointer parent")
    else:
        key = KeyMemory(kind == "fixed")
    key.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return key.cuda().eval(), row


@torch.no_grad()
def bank(model, policy, data, n=224, length=2048):
    ids = data[: n * (length + 1)].reshape(n, length + 1).cuda()
    x, y = ids[:, :-1].contiguous(), ids[:, 1:].contiguous()
    h = torch.empty(n, length, 192, device="cuda")
    base = torch.empty(n, length, 256, device="cuda")
    surprise = torch.empty(n, length, device="cuda")
    for i, b in enumerate(x.split(4)):
        sl = slice(4 * i, 4 * i + len(b))
        hidden, bare, lp, _ = encode(model, b, policy)
        h[sl] = hidden
        base[sl] = lp
        surprise[sl] = -bare.gather(-1, y[sl, :, None]).squeeze(-1)
    return h, x, y, surprise, base


@torch.no_grad()
def validate(model, policy, key, valid):
    means = []
    for row in valid.unfold(0, 4097, 4096):
        x, y = row[:-1][None].cuda(), row[1:][None].cuda()
        h, bare, base, _ = encode(model, x, policy)
        logp = [
            base,
            key.read(h, x, bare, base),
            key.read(h, x, bare, base, mode="same"),
        ]
        means.append(
            torch.stack(
                [-z.gather(-1, y[..., None]).mean() / math.log(2) for z in logp]
            )
        )
    return torch.stack(means).mean(0).tolist()


def run(root, folder, seed, steps=900, kinds=("learned", "fixed")):
    env = environment()
    folder.mkdir(parents=True, exist_ok=True)
    train, sha = tiny_shakespeare_bytes("train", offline=True)
    valid, val_sha = tiny_shakespeare_bytes("validation", offline=True)
    model, policy, meta = model_pair(root, seed)
    if meta["train_sha256"] != sha or meta["validation_sha256"] != val_sha:
        raise ValueError("split mismatch")
    # Sample contiguous windows across the full training slice.
    rng = torch.Generator().manual_seed(74000 + seed)
    starts = torch.randint(len(train) - 2048, (224,), generator=rng)
    sample = train[starts[:, None] + torch.arange(2049)]
    rows = torch.randint(224, (steps, 4), generator=rng)
    queries = torch.randint(2048, (steps, 4, 128), generator=rng)
    schedule = digest(sample) + digest(rows) + digest(queries)
    print("caching", seed, flush=True)
    h, x, y, surprise, base = bank(model, policy, sample.flatten())
    rows, queries = rows.cuda(), queries.cuda()
    for kind in kinds:
        path = folder / f"{kind}_{seed}.pt"
        if path.exists() or path.with_suffix(".json").exists():
            raise FileExistsError(path)
        _seed_all(seed)
        key = KeyMemory(kind == "fixed").cuda()
        opt = torch.optim.AdamW(
            [
                {"params": [key.project.weight], "lr": 0.002},
                {"params": key.control.parameters(), "lr": 0.002},
                {"params": [key.weights], "lr": 0.025},
            ],
            weight_decay=0.001,
        )
        start = time.perf_counter()
        curve = []
        for i, (r, idx) in enumerate(zip(rows, queries, strict=True)):
            factor = 0.55 + 0.45 * math.cos(math.pi * i / steps)
            for g, lr in zip(opt.param_groups, (0.002, 0.002, 0.025), strict=True):
                g["lr"] = lr * factor
            b = base[r[:, None], idx]
            want = y[r[:, None], idx]
            target = b.gather(2, want[..., None]).squeeze(-1)
            opt.zero_grad(set_to_none=True)
            loss = key.loss(h[r], x[r], y[r], surprise[r], idx, target, b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                key.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            if (i + 1) % 300 == 0 or i + 1 == steps:
                curve.append(
                    {
                        "step": i + 1,
                        "batch_gain_bpb": float(-target.mean() - loss.detach())
                        / math.log(2),
                    }
                )
                print(seed, kind, curve[-1], flush=True)
        seconds = time.perf_counter() - start
        scores = validate(model, policy, key, valid)
        print(
            "valid exact,full,same",
            seed,
            kind,
            scores,
            key.weights.tolist(),
            flush=True,
        )
        with path.open("xb") as f:
            torch.save(key.state_dict(), f)
        info = {
            "environment": env,
            "seed": seed,
            "kind": kind,
            "base_sha256": meta["checkpoint_sha256"],
            "policy_sha256": _file_sha256(root / "extended" / f"policy_{seed}.pt"),
            "train_sha256": sha,
            "validation_sha256": val_sha,
            "schedule_sha256": schedule,
            "steps": steps,
            "seconds": seconds,
            "trainable": sum(p.numel() for p in key.parameters() if p.requires_grad),
            "total": sum(p.numel() for p in key.parameters()),
            "curve": curve,
            "validation": dict(zip(("exact", "full", "same"), scores, strict=True)),
            "weights": key.weights.tolist(),
            "checkpoint_sha256": _file_sha256(path),
        }
        write_json(path.with_suffix(".json"), info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=[3109])
    p.add_argument("--steps", type=int, default=900)
    a = p.parse_args()
    for seed in a.seeds:
        run(a.root, a.folder, seed, a.steps)

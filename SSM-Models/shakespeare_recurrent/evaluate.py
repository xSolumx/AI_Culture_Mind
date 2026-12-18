"""Paired test scores and target alignment for the selected final weights."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import torch
from pure_f4_delta_ssm_v1_3.benchmark_train import _file_sha256, _seed_all
from pure_f4_delta_ssm_v1_3.data import tiny_shakespeare_bytes
from pure_f4_delta_ssm_v1_3.dynamic_eval import score_text
from pure_f4_delta_ssm_v1_3.dynamic_keys import SuffixPolicy
from pure_f4_delta_ssm_v1_3.lean_quality import environment, write_json
from pure_f4_delta_ssm_v1_3.trefoil_keys import load_policy, train_policy
from pure_f4_delta_ssm_v1_3.trefoil_train import restore, score

from .train import SEEDS, load

REFERENCES = {"duet": ("cohort", "student"), "siso": ("distilled", "mamba3")}


def windows(stream, length):
    # Preserve the historical 8-window batches for the short contexts.
    for xy in stream.unfold(0, length + 1, length).split(8 if length <= 256 else 1):
        yield xy[:, :-1], xy[:, 1:]


def student(base, output, arm, seed):
    if arm in REFERENCES:
        folder, name = REFERENCES[arm]
        row = json.loads((base / folder / f"{name}_{seed}.json").read_text())
        return restore(base / folder, name, seed), row
    return load(output / arm, seed)


def policy_for(base, output, arm, seed):
    if arm in REFERENCES:
        return load_policy(base, "student" if arm == "duet" else "distilled", seed)
    path = output / arm / f"policy_{seed}.pt"
    row = json.loads(path.with_suffix(".json").read_text())
    if (
        _file_sha256(path) != row["policy_sha256"]
        or _file_sha256(output / arm / f"hybrid_{seed}.pt") != row["base_sha256"]
    ):
        raise ValueError("policy mismatch")
    policy = SuffixPolicy()
    policy.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return policy.cuda().eval()


def fit_policy(output, arm, seed, m, row):
    path = output / arm / f"policy_{seed}.pt"
    if path.exists():
        policy_for(None, output, arm, seed)
        return
    data, sha = tiny_shakespeare_bytes("train", offline=True)
    if row["train_sha256"] != sha:
        raise ValueError("training split changed")
    _seed_all(seed)
    p = SuffixPolicy().cuda()
    info = train_policy(
        SimpleNamespace(backbone=m, select_length=True, policy=p), data, seed
    )
    with path.open("xb") as f:
        torch.save(p.state_dict(), f)
    write_json(
        path.with_suffix(".json"),
        dict(
            policy_sha256=_file_sha256(path),
            base_sha256=row["checkpoint_sha256"],
            **info,
        ),
    )


def check(row, ref, arm):
    fields = (
        "train_sha256",
        "seed",
        "validation_sha256",
        "teacher_sha256",
        "training_target_sha256",
    )
    if arm == "extended":
        fields = fields[:-1]
        data, _ = tiny_shakespeare_bytes("train", offline=True)
        starts = torch.randint(
            len(data) - 256,
            (6000, 8),
            generator=torch.Generator().manual_seed(row["seed"]),
        )
        targets = data[starts[:, :, None] + torch.arange(1, 257)]
        for batch, expected in ((targets[:3000], ref), (targets, row)):
            if (
                hashlib.sha256(batch.numpy().tobytes()).hexdigest()
                != expected["training_target_sha256"]
            ):
                raise ValueError("long training sample stream differs")
    if (
        any(row[k] != ref[k] for k in fields)
        or row["validation"]["target_sha256"] != ref["validation"]["target_sha256"]
        or row["tokens"] != (12288000 if arm == "extended" else 6144000)
        or row["steps"] != (6000 if arm == "extended" else 3000)
    ):
        raise ValueError("unpaired exposure")
    if arm not in REFERENCES:
        drop = 0.075 if arm == "extended" else 0.025
        if (
            row["config"] != {"attention": True, "dropout": drop}
            or row["lr"] != 0.005
            or row["parameters"] != 856512
        ):
            raise ValueError("unplanned model")


def evaluate(base, output, extended):
    arms = [*REFERENCES, "light"] + (["extended"] if extended else [])
    ref = json.loads((base / "evaluate.json").read_text())
    records = {}
    for seed in SEEDS:
        for arm in arms:
            model, r = student(base, output, arm, seed)
            check(r, ref["rows"][f"student_{seed}"], arm)
            if arm not in REFERENCES:
                fit_policy(output, arm, seed, model, r)
    test, digest = tiny_shakespeare_bytes("test", offline=True)
    if digest != ref["test_sha256"]:
        raise ValueError("test data changed")
    for seed in SEEDS:
        for arm in arms:
            model, r = student(base, output, arm, seed)
            policy = policy_for(base, output, arm, seed)
            combined = SimpleNamespace(
                backbone=model, select_length=True, policy=policy
            )
            result = {
                str(n): score_text(combined, windows(test, n)) for n in (128, 256, 4096)
            }
            for n in ("128", "256"):
                reference = ref["rows"][f"student_{seed}"]["test"][n]
                if result[n]["target_sha256"] != reference["target_sha256"]:
                    raise ValueError("test target mismatch")
                if arm in REFERENCES:
                    name = "student" if arm == "duet" else "distilled"
                    old = ref["rows"][f"{name}_{seed}"]
                    if (
                        old["checkpoint_sha256"] != r["checkpoint_sha256"]
                        or abs(result[n]["base_bpb"] - old["test"][n]["bpb"][-1]) > 1e-5
                    ):
                        raise ValueError("historical score not reproduced")
            if arm in REFERENCES:
                name = "student" if arm == "duet" else "distilled"
                cal = json.loads((base / "copy.json").read_text())["results"][
                    f"{name}_{seed}"
                ]
            else:
                cal = json.loads((output / arm / f"policy_{seed}.json").read_text())
            records[f"{arm}_{seed}"] = {"test": result, "training": r, "policy": cal}
            print(
                seed,
                arm,
                [
                    round(result[n][k], 6)
                    for n in ("256", "4096")
                    for k in ("base_bpb", "integrated_bpb")
                ],
                flush=True,
            )
    for n in ("128", "256", "4096"):
        if len({r["test"][n]["target_sha256"] for r in records.values()}) != 1:
            raise ValueError("unequal targets")
    ablations = {}
    for arm in ("direct", "noattention", "main"):
        m, r = load(output / arm, 3109)
        if (
            r["training_target_sha256"]
            != records["light_3109"]["training"]["training_target_sha256"]
        ):
            raise ValueError("changed training targets")
        ablations[arm] = {"training": r, "test256": score(m, test, 256)}
        print(arm, ablations[arm]["test256"]["bpb"], flush=True)
    means = {
        arm: {
            n: {
                k: mean(records[f"{arm}_{seed}"]["test"][n][k] for seed in SEEDS)
                for k in ("base_bpb", "integrated_bpb")
            }
            for n in ("128", "256", "4096")
        }
        for arm in arms
    }
    print(means, flush=True)
    write_json(
        output / "quality.json",
        {
            "environment": environment(),
            "test_sha256": digest,
            "means": means,
            "rows": records,
            "development": ablations,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--extended", action="store_true")
    a = p.parse_args()
    evaluate(a.base, a.output, a.extended)

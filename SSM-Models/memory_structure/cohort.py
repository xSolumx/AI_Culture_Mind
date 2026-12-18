"""Paired blind training and compilation. Evaluate the saved products separately."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from .compiler import agreement, close, comparisons
from .model import AddressModel
from .train import train
from .world import episodes, law

HERE = Path(__file__).parent
SEEDS = (3251, 3271, 3299)
WORLDS = ("q8", "d4", "s3")
VIEWS = ("spin", "vector")


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def environment():
    if torch.cuda.get_device_capability() != (7, 5):
        raise RuntimeError("confirmation requires native SM75")
    return {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "sources": {f.name: digest(f) for f in sorted(HERE.glob("*.py"))},
        "protocol": digest(HERE / "PROTOCOL.md"),
    }


def attempt(relation):
    try:
        program = close(relation, 4)
    except ValueError as exc:
        return {"refusal": str(exc)}
    return {name: x.tolist() for name, x in vars(program).items()}


def export(model):
    relation = comparisons(model)
    consensus = agreement(relation)
    return {
        "weights": {k: v.detach().cpu().tolist() for k, v in model.named_parameters()},
        "threshold": model.cut.sigmoid().item(),
        "raw": attempt(relation),
        "compiled": attempt(consensus),
        "changed_pairs": int((relation != consensus).sum()),
    }


def run(path):
    if path.exists():
        raise FileExistsError(path)
    artifact = {"environment": environment(), "rows": []}
    for name in WORLDS:
        for seed in SEEDS:
            data = episodes(law(name, seed), seed + 1, 400, 256)
            for view in VIEWS:
                torch.manual_seed(seed + 2)
                initial = AddressModel(4, view).cuda()
                negative = attempt(agreement(comparisons(initial)))
                model, trace = train(data, seed + 2, view, "cuda")
                row = dict(
                    world=name,
                    seed=seed,
                    view=view,
                    initial=negative,
                    trace=trace,
                    **export(model),
                )
                artifact["rows"].append(row)
                print(
                    name,
                    seed,
                    view,
                    trace[-1],
                    row["changed_pairs"],
                    row["compiled"].get(
                        "refusal", len(row["compiled"].get("table", []))
                    ),
                    flush=True,
                )
    path.parent.mkdir(exist_ok=True)
    with path.open("x") as f:
        json.dump(artifact, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    run(parser.parse_args().path)

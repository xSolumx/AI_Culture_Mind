"""Unique-partition audit on old weights and a fresh paired cohort."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .audit import inspect, mapping
from .cohort import SEEDS, VIEWS, WORLDS, digest, environment, export
from .infer import infer
from .model import AddressModel
from .train import train
from .world import episodes, law

NEW = (3371, 3391, 3413)


def recover(model):
    solutions = infer(model)
    return [
        {"interval": [lo, hi], "transitions": p.transitions.tolist()}
        for lo, hi, p in solutions
    ]


def check(row, model):
    torch.manual_seed(row["seed"] + 2)
    untrained = recover(AddressModel(4, row["view"]).cuda())
    direct = recover(model)
    truth = law(row["world"], row["seed"])

    def exact(candidate):
        return (
            "transitions" in candidate
            and mapping(np.asarray(candidate["transitions"]), truth) is not None
        )

    return {
        "direct": direct,
        "untrained": untrained,
        "correct": {
            "direct": len(direct) == 1 and exact(direct[0]),
            "untrained": len(untrained) == 1 and exact(untrained[0]),
            "raw": exact(row["raw"]),
            "compiled": exact(row["compiled"]),
        },
    }


def run(source, output):
    prior = json.loads(source.read_text())
    results = {
        "environment": environment(),
        "plan": digest(Path(__file__).with_name("FOLLOWUP.md")),
        "prior": digest(source),
        "rows": [],
    }
    if [(r["world"], r["seed"], r["view"]) for r in prior["rows"]] != [
        (name, seed, view) for name in WORLDS for seed in SEEDS for view in VIEWS
    ]:
        raise ValueError("wrong input cohort")
    for row in prior["rows"]:
        key = {k: row[k] for k in ("world", "seed", "view")}
        results["rows"].append({**key, **check(row, inspect(row, "cuda"))})
    for name in WORLDS:
        for seed in NEW:
            data = episodes(law(name, seed), seed + 1, 400, 256)
            for view in VIEWS:
                model, trace = train(data, seed + 2, view, "cuda")
                row = dict(
                    world=name, seed=seed, view=view, trace=trace, **export(model)
                )
                result = check(row, model)
                results["rows"].append({**row, **result})
                print(
                    name,
                    seed,
                    view,
                    len(result["direct"]),
                    result["correct"],
                    flush=True,
                )
    with output.open("x") as f:
        json.dump(results, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.input, args.output)

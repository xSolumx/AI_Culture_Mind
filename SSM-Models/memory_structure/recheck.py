"""Recheck saved order models with explicit widths. No optimizer or label queries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .audit import inspect
from .cohort import digest, environment
from .order import evaluate, select, task
from .world import law


def run(source, output):
    rows = []
    for row in json.loads(source.read_text())["rows"]:
        world, seed, bit = row["world"], row["seed"], row["newest_symbol"]
        truth = law(world, seed)
        choice = torch.tensor(row["decision_logits"])
        model = inspect({**row, "view": "spin"}, "cuda")
        options, winner, reports = select(model, choice, task(truth, seed, bit))
        if (options, winner, reports) != (row["options"], row["winner"], row["replay"]):
            raise ValueError("saved weights did not recover the original program")
        picked = options[winner] if winner is not None else None
        result = {
            "world": world,
            "seed": seed,
            "direct": evaluate(picked, truth, bit, choice, seed),
            "overlap": evaluate(row["compiled"], truth, bit, choice, seed),
        }
        rows.append(result)
        print(world, seed, result["direct"]["pass"], result["overlap"]["pass"])
    with output.open("x") as f:
        json.dump(
            {
                "environment": environment(),
                "source_sha256_lf": digest(source),
                "rows": rows,
            },
            f,
            indent=2,
        )
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.input, args.output)

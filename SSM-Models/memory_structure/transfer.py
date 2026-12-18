"""Execute the earlier local order learners as reference walkers without training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .audit import inspect, mapping
from .cohort import WORLDS, digest, environment
from .order import SEEDS
from .path_audit import measure
from .world import law


def run(source, output):
    artifact = json.loads(source.read_text())
    rows = artifact["rows"]
    if [(r["world"], r["seed"]) for r in rows] != [
        (w, s) for w in WORLDS for s in SEEDS
    ]:
        raise ValueError("unexpected cohort")
    results = []
    for row in rows:
        model = inspect({**row, "view": "spin"}, "cuda")
        if row["winner"] is None:
            raise ValueError("no original program")
        # Use only the direct candidate selected by the original answer replay.
        chosen = row["options"][row["winner"]]
        walker = {
            "decision": row["decision_logits"],
            "compiled": chosen,
            "seed": row["seed"],
        }
        world = row["world"]
        truth = law(world, row["seed"])
        newest = (WORLDS.index(world) + SEEDS.index(row["seed"])) % 2
        correct = (np.array(walker["decision"]) > 0).tolist() == [
            newest == 0,
            newest == 1,
        ]
        graph = mapping(np.asarray(chosen["transitions"]), truth) is not None
        scores = {
            length: measure(walker, model, length, truth, newest)
            for length in (3, 8, 32, 128)
        }
        passed = (
            graph
            and correct
            and all(
                s[k]["compiled"]["routes"] == 32
                for s in scores.values()
                for k in ("base", "edit")
            )
        )
        print(world, row["seed"], passed, flush=True)
        results.append(
            {
                "world": world,
                "seed": row["seed"],
                "view": "spin",
                "passed": passed,
                "graph": graph,
                "meanings": correct,
                "scores": scores,
            }
        )
    with output.open("x") as f:
        json.dump(
            {
                "source_sha256_lf": digest(source),
                "environment": environment(),
                "rows": results,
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

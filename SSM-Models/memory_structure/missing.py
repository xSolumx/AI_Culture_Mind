"""Paired local supervision study with no table repair from labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .audit import mapping
from .cohort import WORLDS, digest, environment, export
from .order import learn, task
from .path_audit import measure
from .world import law

SEEDS = (3821, 3847, 3863)


def run(output):
    result = {
        "environment": environment(),
        "plan": digest(Path(__file__).with_name("MISSING_PROTOCOL.md")),
        "rows": [],
    }
    for wi, world in enumerate(WORLDS):
        for si, seed in enumerate(SEEDS):
            truth = law(world, seed)
            newest = (wi + si) % 2
            data = task(truth, seed, newest)
            for hide in (False, True):
                model, choice, history = learn(data, seed + 2, hide_missing=hide)
                row = dict(
                    world=world,
                    seed=seed,
                    hidden=hide,
                    missing=int((data[-1] == -1).sum()),
                    history=history,
                    decision=choice.tolist(),
                    **export(model),
                )
                row["meanings"] = (choice > 0).tolist() == [newest == 0, newest == 1]
                row["graph"] = (
                    "transitions" in row["compiled"]
                    and mapping(np.asarray(row["compiled"]["transitions"]), truth)
                    is not None
                )
                row["scores"] = {
                    length: measure(row, model, length, truth, newest)
                    for length in (3, 8, 32, 128)
                }
                row["passed"] = (
                    row["graph"]
                    and row["meanings"]
                    and all(
                        s[k]["compiled"]["routes"] == 32
                        for s in row["scores"].values()
                        for k in ("base", "edit")
                    )
                )
                print(
                    world,
                    seed,
                    "masked" if hide else "all",
                    row["meanings"],
                    row["graph"],
                    row["passed"],
                    flush=True,
                )
                result["rows"].append(row)
    with output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)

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
BALANCE_SEEDS = (3911, 3923, 3943)


def balanced(truth, seed, newest):
    import torch

    source = [task(truth, seed + 100000 * i, newest) for i in range(3)]
    all_data = tuple(
        torch.cat(parts).flatten(0, 1) for parts in zip(*source, strict=True)
    )
    present = torch.where(all_data[-1] != -1)[0][:102400].reshape(400, 256)
    absent = torch.where(all_data[-1] == -1)[0][:51200].reshape(400, 128)
    mixed = torch.cat([present[:, :128], absent], 1)
    return [tuple(x[idx] for x in all_data) for idx in (mixed, present)]


def run(output, balance=False, view="spin"):
    result = {
        "environment": environment(),
        "plan": digest(
            Path(__file__).with_name(
                "BALANCE_PROTOCOL.md" if balance else "MISSING_PROTOCOL.md"
            )
        ),
        "rows": [],
    }
    for wi, world in enumerate(WORLDS):
        for si, seed in enumerate(BALANCE_SEEDS if balance else SEEDS):
            truth = law(world, seed)
            newest = (wi + si) % 2
            both = (
                balanced(truth, seed, newest)
                if balance
                else [task(truth, seed, newest)] * 2
            )
            for hide in (False, True):
                data = both[int(hide)]
                model, choice, history = learn(
                    data, seed + 2, hide_missing=hide and not balance, view=view
                )
                row = dict(
                    world=world,
                    view=view,
                    seed=seed,
                    hidden=hide and not balance,
                    training=("present" if hide else "mixed")
                    if balance
                    else ("masked" if hide else "full"),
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
                    row["training"],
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
    parser.add_argument("--balance", action="store_true")
    parser.add_argument("--view", choices=["spin", "vector"], default="spin")
    args = parser.parse_args()
    run(args.output, args.balance, args.view)

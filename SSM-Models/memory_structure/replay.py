"""Reject candidate address systems contradicted by observed retrieval answers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .audit import mapping
from .cohort import digest, environment
from .model import latest
from .world import episodes, law


def replay(candidates, data):
    """No reference state, labels, cardinality or additional retrieval queries."""
    words, values, answers = data
    paths = words.numpy()
    records = []
    for candidate in candidates:
        transitions = np.asarray(candidate["transitions"])
        table = np.column_stack((transitions, np.arange(len(transitions))))
        keys = np.zeros(paths.shape[:-1], dtype=np.int64)
        for symbol in np.moveaxis(paths, -1, 0):
            keys = table[keys, symbol]
        matches = torch.from_numpy(keys[..., :-1] == keys[..., -1:])
        mistakes = (latest(matches, values) != answers).flatten()
        positions = mistakes.nonzero()
        records.append(
            {
                "states": len(table),
                "errors": int(mistakes.sum()),
                "first_error": int(positions[0, 0]) + 1 if len(positions) else None,
            }
        )
    survivors = [i for i, record in enumerate(records) if record["errors"] == 0]
    return (survivors[0] if len(survivors) == 1 else None), records


def run(source, output):
    results = []
    for row in json.loads(source.read_text())["rows"]:
        seed = row["seed"]
        truth = law(row["world"], seed)
        data = episodes(truth, seed + 1, 400, 256)
        selected, counts = replay(row["direct"], data)
        correct = (
            selected is not None
            and mapping(np.asarray(row["direct"][selected]["transitions"]), truth)
            is not None
        )
        report = {k: row[k] for k in ("world", "seed", "view")}
        report.update(candidates=counts, selected=selected, correct=correct)
        if len(counts) > 1:
            print(report)
        results.append(report)
    with output.open("x") as f:
        json.dump(
            {
                "environment": environment(),
                "source_sha256_lf": digest(source),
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

"""Post-hoc analysis of thresholds, with no fitting or changes to the saved models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .audit import inspect, mapping
from .cohort import digest, environment
from .compiler import comparisons, vocabulary
from .world import endpoints, law


def interval(scores, equivalent):
    """All strict thresholds t in [max_different, min_same) separate the classes."""
    return [float(scores[~equivalent].max()), float(scores[equivalent].min())]


@torch.no_grad()
def run(source, output):
    saved = json.loads(source.read_text())
    rows = []
    words = vocabulary(4, 4)
    for row in saved["rows"]:
        if "training" in row and "view" not in row:
            row = {**row, "view": "spin"}
        model = inspect(row, "cuda")
        truth = law(row["world"], row["seed"])
        state = endpoints(truth, words.numpy())
        equivalent = state[:, None] == state
        # Post-hoc use of true classes to report margins, never choose a threshold.
        states = model.encode(words.cuda())
        similarity = (states @ states.T).cpu().numpy()
        raw = comparisons(model).astype(float)
        counts = raw.sum(1)
        overlap = 2 * (raw @ raw.T) / (counts[:, None] + counts[None, :])
        # Does reversing every word preserve all equalities? In the reverse
        # automaton the same symbol acts on the left of the current product.
        if "refusal" in row["compiled"]:
            reverse_preserves = None
        else:
            table = np.asarray(row["compiled"]["table"])
            symbols = np.asarray(row["compiled"]["transitions"])[0]
            reverse_preserves = mapping(table[symbols].T, truth) is not None
        rows.append(
            {
                **({"training": row["training"]} if "training" in row else {}),
                "world": row["world"],
                "view": row["view"],
                "seed": row["seed"],
                "similarity": interval(similarity, equivalent),
                "learned_cut": row["threshold"],
                "overlap": interval(overlap, equivalent),
                "reversal_preserves_equivalence": reverse_preserves,
            }
        )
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
    for view in sorted({r.get("training", r["view"]) for r in rows}):
        subset = [r for r in rows if r.get("training", r["view"]) == view]
        for key in ("similarity", "overlap"):
            print(
                view,
                key,
                "separable",
                sum(r[key][0] < r[key][1] for r in subset),
                "common interval",
                max(r[key][0] for r in subset),
                min(r[key][1] for r in subset),
            )
        print(view, "reversal", [r["reversal_preserves_equivalence"] for r in subset])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.input, args.output)

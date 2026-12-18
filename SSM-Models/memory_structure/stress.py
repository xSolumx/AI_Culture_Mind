"""Post-hoc stress test. Vary memory load, address length and write positions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .cohort import digest, environment
from .compiler import lookup
from .order import orient
from .world import endpoints, law


def sample(truth, seed, count, batch=96):
    rng = np.random.default_rng(seed + count * 937 + 80000)
    names = rng.integers(8, size=(batch, count + 1, 4))
    widths = rng.integers(1, 5, size=(batch, count + 1, 1))
    names[np.arange(4) < 4 - widths] = -1
    values = rng.integers(255, size=(batch, count))
    words = rng.integers(4, size=(batch, count + 1, 31))
    words[np.arange(31) >= rng.integers(5, 32, size=(batch, count + 1, 1))] = 4
    # Random positions for two aliases. Independent lookup includes incidental hits.
    for i in range(batch):
        if i % 3 == 0:
            names[i, -1, -1] = 254
            continue
        slots = rng.choice(count, size=min(2, count), replace=False)
        names[i, slots] = names[i, -1]
        if len(slots) == 2:
            values[i, slots] = rng.choice(255, size=2, replace=False)
    # Use independent words with the desired endpoint. Only the generator sees it.
    pool = words.copy()
    keys = endpoints(truth, pool)
    for i in range(batch):
        if i % 3 == 0:
            continue
        mask = (names[i, :-1] == names[i, -1]).all(-1)
        # Only force two random matching names. Keep all other writes as sampled.
        matches = np.flatnonzero(mask)
        chosen = rng.choice(matches, size=min(2, len(matches)), replace=False)
        alternatives = np.argwhere(keys[:, :-1] == keys[i, -1])
        sample_ids = rng.choice(len(alternatives), size=len(chosen))
        words[i, chosen] = pool[tuple(alternatives[sample_ids].T)]
    return names, words, values


def evaluate(row, count):
    truth = law(row["world"], row["seed"])
    names, words, values = sample(truth, row["seed"], count)
    ids = endpoints(truth, words)
    expected = []
    for ns, ks, vs in zip(names, ids, values, strict=True):
        found = [
            int(v)
            for n, k, v in zip(ns[:-1], ks[:-1], vs, strict=True)
            if k == ks[-1] and np.array_equal(n, ns[-1])
        ]
        expected.append([found[-1], found[0]] if found else [-1, -1])
    target = np.array(expected)[:, [row["newest_symbol"], 1 - row["newest_symbol"]]]
    t = np.asarray(row["options"][row["winner"]]["transitions"])
    table = np.column_stack([t, np.arange(len(t))])
    state = np.zeros(words.shape[:-1], dtype=np.int64)
    for token in np.moveaxis(words, -1, 0):
        state = table[state, token]
    ns, ks, vs = [torch.tensor(a, device="cuda") for a in (names, state, values)]
    outputs = []
    for z in row["decision_logits"]:
        fwd = torch.full((len(ns),), z > 0, device="cuda")
        outputs.append(
            lookup(
                orient(ns, fwd),
                orient(ks[..., None], fwd).squeeze(-1),
                vs if z > 0 else vs.flip(-1),
            )
            .cpu()
            .numpy()
        )
    correct = np.stack(outputs, axis=1) == target
    changing = target[:, 0] != target[:, 1]
    return {
        "writes": count,
        "queries": target.size,
        "correct": int(correct.sum()),
        "absent": int((target == -1).sum()),
        "different": int(changing.sum()),
        "direction_pairs": int(correct[changing].all(1).sum()),
    }


def run(source, output):
    results = []
    for row in json.loads(source.read_text())["rows"]:
        if row["winner"] is None:
            raise ValueError("missing direct program")
        for count in (1, 7, 31, 127, 511):
            results.append(
                {"seed": row["seed"], "world": row["world"], **evaluate(row, count)}
            )
    print(
        {
            k: sum(r[k] for r in results)
            for k in ("correct", "queries", "different", "direction_pairs", "absent")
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

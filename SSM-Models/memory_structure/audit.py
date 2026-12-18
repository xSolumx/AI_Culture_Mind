"""Post-hoc audit of saved weights. Never pass the reference rule to the compiler."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .cohort import SEEDS, VIEWS, WORLDS, digest, environment, export
from .compiler import Program, agreement, comparisons, lookup, vocabulary
from .model import AddressModel, latest
from .world import endpoints, law

LENGTHS = (7, 16, 63, 256, 1024, 4096, 16384)

# The original training artifact predates the length-delimited lookup fix.
# Permit this one source migration and verify the regenerated tables below.
LOOKUP_MIGRATION = (
    "234ed055aa31ae17d5e9cd52fc7d69e8b0f95076143c27ed8c36e6b47b008172",
    "97fc4435b27309f374c8e6f4c061fcda9dac95b2205ee5c6ad21029f6009c0e7",
)


def mapping(candidate, truth):
    """Bijection fixing the origin and preserving every labeled edge, or None."""
    if candidate.shape != truth.shape:
        return None
    labels = {0: 0}
    pending = [0]
    while pending:
        i = pending.pop()
        for j, k in zip(candidate[i].tolist(), truth[labels[i]].tolist(), strict=True):
            if j not in labels:
                pending.append(j)
                labels[j] = k
            if labels[j] != k:
                return None
    if len(set(labels.values())) != len(truth):
        return None
    return [labels[i] for i in range(len(truth))]


def inspect(row, device):
    model = AddressModel(4, row["view"]).to(device).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            param.copy_(torch.tensor(row["weights"][name]))
    regenerated = export(model)
    if regenerated != {key: row[key] for key in regenerated}:
        raise ValueError("weights do not reproduce saved comparisons")
    return model


def example(model, truth):
    words = vocabulary(4, 4).numpy()
    states = endpoints(truth, words)
    same = states[:, None] == states
    raw = comparisons(model)
    voted = agreement(raw)
    report = {
        "raw_wrong": int((raw != same).sum()),
        "after_wrong": int((voted != same).sum()),
    }
    changed = np.argwhere(raw != voted)
    if len(changed):
        a, b = changed[0]
        report["example"] = {
            "words": ["".join(str(t) for t in words[i] if t != 4) for i in (a, b)],
            "counts": [int(raw[i].sum()) for i in (a, b)],
            "shared": int((raw[a] & raw[b]).sum()),
            "model": bool(raw[a, b]),
            "overlap": bool(voted[a, b]),
            "truth": bool(same[a, b]),
        }
    return report


def pairs(truth, seed, length, count=48):
    """Create matched histories. Only one write changes, by one transposition."""
    rng = np.random.default_rng(seed + 31 * length)
    words = rng.integers(4, size=(count, 9, length), dtype=np.int16)
    states = endpoints(truth, words)
    # Synthesize two independent aliases by choosing suitable four-symbol tails.
    tails = np.indices((4,) * 4).reshape(4, -1).T
    start = endpoints(truth, words[:, (0, 4), :-4])
    reach = np.broadcast_to(start[..., None], (*start.shape, len(tails)))
    for token in tails.T:
        reach = truth[reach, token]
    changes = (
        truth[truth[0, tails[:, 2]], tails[:, 3]]
        != truth[truth[0, tails[:, 3]], tails[:, 2]]
    )
    for i in range(count):
        for j, slot in enumerate((0, 4)):
            eligible = np.flatnonzero((reach[i, j] == states[i, -1]) & changes)
            words[i, slot, -4:] = tails[rng.choice(eligible)]
        for j in (2, 6):
            if states[i, j] == states[i, -1]:
                words[i, j, -1] = (words[i, j, -1] + 1) % 4
    edited = words.copy()
    edited[:, 4, -2:] = words[:, 4, -2:][:, ::-1]
    # All records have a shared last name byte. Some are strict suffixes.
    family = rng.integers(0, 16, size=(count, 4), dtype=np.int64)
    names = np.broadcast_to(family[:, None, :], (count, 9, 4)).copy()
    width = np.arange(count) % 4 + 1
    for i, w in enumerate(width):
        names[i, :, : 4 - w] = -1
        other = 1 + w % 4
        names[i, 1::2] = family[i]
        names[i, 1::2, : 4 - other] = -1
        if i % 3 == 0:
            names[i, 0] = names[i, 1]
    values = rng.integers(4, 16, size=(count, 8), dtype=np.int64)
    values[:, 4] = 4 + ((values[:, 0] - 4 + rng.integers(1, 12, count)) % 12)
    return (
        np.concatenate((words, edited)),
        np.tile(names, (2, 1, 1)),
        np.tile(values, (2, 1)),
    )


def reference(names, states, values):
    answers = []
    for ns, ks, vs in zip(names, states, values, strict=True):
        memory = {}
        for name, key, value in zip(ns[:-1], ks[:-1], vs, strict=True):
            memory[tuple(name), key] = value
        answers.append(memory.get((tuple(ns[-1]), ks[-1]), -1))
    return np.asarray(answers)


@torch.no_grad()
def uncompiled(model, words, names, values):
    """Balanced product of the same actions to bound depth and peak allocation."""
    actions = model.actions()
    outputs = []
    for part in words.split(8):
        product = actions[part]
        while product.size(2) > 1:
            n = product.size(2)
            merged = product[:, :, 1::2] @ product[:, :, : n - n % 2 : 2]
            product = torch.cat([merged, product[:, :, -1:]], 2) if n % 2 else merged
        states = product.squeeze(2).flatten(-3)
        sims = (states[:, :-1] * states[:, -1:]).sum(-1) / (8 * len(model.reps))
        outputs.append(model.logits(sims) >= 0)
    return latest(torch.cat(outputs) & (names[:, :-1] == names[:, -1:]).all(-1), values)


def scores(pred, y):
    half = len(y) // 2
    ok = pred == y
    missing = y == -1
    return {
        "correct": int(ok.sum()),
        "pairs": int((ok[:half] & ok[half:]).sum()),
        "correct_absence": int((ok & missing).sum()),
        "false_miss": int(((pred == -1) & ~missing).sum()),
        "overwrite": int((ok[:half] & ~missing[half:]).sum()),
    }


def evaluate(truth, seed, length, models, programs, device):
    words, names, values = pairs(truth, seed, length)
    states = endpoints(truth, words)
    y = reference(names, states, values)
    half = len(y) // 2
    if not (
        np.array_equal(y[:half], values[:half, 4])
        and np.array_equal(
            y[half:], np.where(np.arange(half) % 3 == 0, -1, values[:half, 0])
        )
    ):
        raise ValueError("invalid counterfactual pair")
    ns, vs = [torch.as_tensor(x, device=device) for x in (names, values)]
    x = torch.as_tensor(words, device=device, dtype=torch.long)

    def retrieve(keys):
        pred = lookup(ns, torch.as_tensor(keys, device=device), vs)
        return scores(pred.cpu().numpy(), y)

    literal = (x[:, :-1] == x[:, -1:]).all(-1) & (ns[:, :-1] == ns[:, -1:]).all(-1)
    results = {
        "queries": len(y),
        "absences": int((y == -1).sum()),
        "overwrites": int((y[half:] != -1).sum()),
        "literal": scores(latest(literal, vs).cpu().numpy(), y),
        "name_only": retrieve(np.zeros_like(states)),
        "oracle": retrieve(states),
    }
    if results["oracle"]["correct"] != len(y):
        raise ValueError("dynamic lookup failed independent replay")
    for view, model in models.items():
        if length <= 4096:
            pred = uncompiled(model, x, ns, vs)
            results[view + "_neural"] = scores(pred.cpu().numpy(), y)
        if view in programs:
            program = programs[view]
            results[view] = retrieve(program.keys(words))
            results[view + "_reversed"] = retrieve(program.keys(words[..., ::-1]))
    return results


def run(source, output):
    artifact = json.loads(source.read_text())
    env = environment()
    if (
        any(
            env["sources"][k] != v
            and not (k == "compiler.py" and (v, env["sources"][k]) == LOOKUP_MIGRATION)
            for k, v in artifact["environment"]["sources"].items()
        )
        or env["protocol"] != artifact["environment"]["protocol"]
    ):
        raise ValueError("source or protocol changed")
    rows = artifact["rows"]
    if [(r["world"], r["seed"], r["view"]) for r in rows] != [
        (w, s, v) for w in WORLDS for s in SEEDS for v in VIEWS
    ]:
        raise ValueError("cohort membership changed")
    report = {"source_sha256_lf": digest(source), "environment": env, "rows": []}
    passed = {v: 0 for v in VIEWS}
    for i in range(0, len(rows), 2):
        models, programs, checks = {}, {}, {}
        name, seed = rows[i]["world"], rows[i]["seed"]
        truth = law(name, seed)
        for row in rows[i : i + 2]:
            view = row["view"]
            models[view] = inspect(row, "cuda")
            check = example(models[view], truth)
            for kind in ("initial", "raw", "compiled"):
                candidate = row[kind]
                if "refusal" in candidate:
                    check[kind] = None
                    continue
                p = Program(**{k: np.asarray(v) for k, v in candidate.items()})
                check[kind] = mapping(p.transitions, truth)
                if kind == "compiled":
                    programs[view] = p
            checks[view] = check
            print(name, seed, view, check, flush=True)
        scores_by_length = {
            length: evaluate(truth, seed, length, models, programs, "cuda")
            for length in LENGTHS
        }
        for view in VIEWS:
            ok = checks[view]["compiled"] is not None and all(
                r[view]["correct"] == r["queries"] for r in scores_by_length.values()
            )
            checks[view]["pass"] = ok
            passed[view] += int(ok)
        report["rows"].append(
            {"world": name, "seed": seed, "checks": checks, "scores": scores_by_length}
        )
    report["passed"] = passed
    print(passed)
    with output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.input, args.output)

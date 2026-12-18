"""Evaluate a learned reference walker on unseen maps, then edit the first edge."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .audit import inspect, mapping
from .cohort import VIEWS, WORLDS, digest, environment
from .compiler import lookup
from .order import orient
from .paths import CURRICULUM, FRESH, SEEDS, draw, trace
from .world import law


def compiled_edges(visible, pool, transitions):
    """Cache lookup results only for this map. First/last reads use real dynamic keys."""
    links, _, _, dest, _, _ = visible
    index = np.zeros(len(pool), dtype=np.int64)
    t = np.column_stack([transitions, np.arange(len(transitions))])
    for token in pool.T:
        index = t[index, token]
    # Compile one local lookup per node, spelling class and direction.
    b, n, d = links.shape
    k = len(t)
    names = torch.full((b * n * k, d + 1, 4), -1, dtype=torch.long)
    names[:, :, -1] = torch.arange(n).repeat_interleave(k).repeat(b)[:, None]
    records = torch.tensor(index[links]).reshape(-1, d).repeat_interleave(k, 0)
    query = torch.arange(k).repeat(b * n)[:, None]
    keys = torch.cat([records, query], 1)
    values = torch.tensor(dest).reshape(-1, d).repeat_interleave(k, 0)
    results = []
    for newest in (False, True):
        fwd = torch.full((b * n * k,), newest)
        hits = lookup(
            orient(names, fwd),
            orient(keys[..., None], fwd).squeeze(-1),
            values if newest else values.flip(1),
        )
        results.append(hits.reshape(b, n, k).numpy())
    return np.stack(results, -1), index


def walk(visible, edges, ids, decisions):
    _, query, bit, _, start, _ = visible
    batch = np.arange(len(start))
    path = []
    here = start
    for q, b in zip(query.T, bit.T, strict=True):
        nxt = edges[batch, here.clip(min=0), ids[q], decisions[b]]
        here = np.where(here < 0, -1, nxt)
        path.append(here)
    return np.stack(path, 1)


@torch.no_grad()
def neural(visible, pool, model, decisions):
    links, query, bit, dest, start, _ = visible
    words = torch.as_tensor(pool, dtype=torch.long, device="cuda")
    states = model.encode(words)
    keys = states[torch.tensor(links, device="cuda")]
    queries = states[torch.tensor(query, device="cuda")]
    logits = model.logits(torch.einsum("bnkd,btd->btnk", keys, queries))
    matches = (logits >= 0).cpu().numpy()
    batch = np.arange(len(start))
    path = []
    here = start
    for i, b in enumerate(bit.T):
        hit = matches[batch, i, here.clip(min=0)]
        slot = np.where(
            decisions[b], hit.shape[1] - 1 - hit[:, ::-1].argmax(1), hit.argmax(1)
        )
        nxt = dest[batch, here.clip(min=0), slot]
        here = np.where((here < 0) | ~hit.any(1), -1, nxt)
        path.append(here)
    return np.stack(path, 1)


def score(pred, reference, values):
    b = np.arange(len(values))
    final = pred[:, -1]
    label = values[b, reference[:, -1]]
    return {
        "routes": int((pred == reference).all(1).sum()),
        "nodes": int((final == reference[:, -1]).sum()),
        "values": int(((final >= 0) & (values[b, final.clip(min=0)] == label)).sum()),
        "miss": int((final < 0).sum()),
    }


def measure(row, model, length, truth, newest):
    rng = np.random.default_rng(60000 + row["seed"] * 31 + length)
    visible, pool = draw(rng, truth, 32, 16, 14, length, long=True)
    links, query, bit, dest, start, values = visible
    path, slot, _ = trace(visible, pool, truth, newest)
    change = dest.copy()
    change[np.arange(len(start)), start, slot[:, 0]] = (path[:, 0] + 1) % dest.shape[1]
    modified = links, query, bit, change, start, values
    edited, _, _ = trace(modified, pool, truth, newest)
    assert np.all(edited[:, 0] != path[:, 0])
    decisions = (np.array(row["decision"]) > 0).astype(np.int64)
    cells = {}
    for kind, inputs, expected in (("base", visible, path), ("edit", modified, edited)):
        stats = {}
        if length <= 8:
            stats["neural"] = score(
                neural(inputs, pool, model, decisions), expected, values
            )
        if "transitions" in row["compiled"]:
            edges, ids = compiled_edges(
                inputs, pool, np.asarray(row["compiled"]["transitions"])
            )
            for name, policy in (("compiled", decisions), ("flipped", 1 - decisions)):
                stats[name] = score(walk(inputs, edges, ids, policy), expected, values)
        cells[kind] = stats
    cells["same_final_node"] = int((path[:, -1] == edited[:, -1]).sum())
    return cells


def run(source, output, early=False):
    artifact = json.loads(source.read_text())
    rows = artifact["rows"]
    seeds = FRESH if artifact.get("fresh") else SEEDS
    if "curriculum_plan" in artifact:
        seeds = CURRICULUM
    views = artifact.get("views", VIEWS)
    if [(r["world"], r["seed"], r["view"]) for r in rows] != [
        (name, seed, view) for name in WORLDS for seed in seeds for view in views
    ]:
        raise ValueError("wrong systems")
    result = {
        "environment": environment(),
        "source_sha256_lf": digest(source),
        "early": early,
        "rows": [],
    }
    for row in rows:
        if early:
            row = {**row, **row["early"]}
        model = inspect(row, "cuda")
        world, seed = row["world"], row["seed"]
        truth = law(world, seed)
        newest = (WORLDS.index(world) + seeds.index(seed)) % 2
        correct = (np.asarray(row["decision"]) > 0).tolist() == [
            newest == 0,
            newest == 1,
        ]
        graph = (
            "transitions" in row["compiled"]
            and mapping(np.asarray(row["compiled"]["transitions"]), truth) is not None
        )
        scores = {n: measure(row, model, n, truth, newest) for n in (3, 8, 32, 128)}
        passed = (
            correct
            and graph
            and all(
                x[k]["compiled"]["routes"] == 32
                for x in scores.values()
                for k in ("base", "edit")
            )
        )
        print(world, seed, row["view"], correct, graph, passed, flush=True)
        result["rows"].append(
            {
                "world": world,
                "seed": seed,
                "view": row["view"],
                "graph": graph,
                "meanings": correct,
                "passed": passed,
                "scores": scores,
            }
        )
    with output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--early", action="store_true")
    args = parser.parse_args()
    run(args.input, args.output, args.early)

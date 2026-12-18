"""A shared differentiable graph walker trained from final values only."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .cohort import VIEWS, WORLDS, digest, environment, export
from .compiler import vocabulary
from .model import AddressModel, last_match
from .world import endpoints, law

SEEDS = (3613, 3631, 3659)


def draw(rng, truth, batch, nodes, degree, steps, *, long=False):
    """Return visible fields and a spelling pool. No hidden labels in either."""
    if long:
        pool = rng.integers(4, size=(8192, 15))
        pool[np.arange(15) >= rng.integers(7, 16, size=(len(pool), 1))] = 4
    else:
        pool = vocabulary(4, 4).numpy()[1:]
    ids = endpoints(truth, pool)
    groups = [np.flatnonzero(ids == i) for i in range(len(truth))]
    links = rng.integers(len(truth), size=(batch, nodes, degree))
    links[:, :, : len(truth)] = np.arange(len(truth))
    links = rng.permuted(links, axis=-1)
    addresses = links.copy()
    for k, options in enumerate(groups):
        mask = addresses == k
        links[mask] = rng.choice(options, size=int(mask.sum()))
    query = rng.integers(len(pool), size=(batch, steps))
    bit = rng.integers(2, size=query.shape)
    dest = rng.integers(nodes, size=links.shape)
    start = rng.integers(nodes, size=batch)
    values = rng.integers(4, size=(batch, nodes))
    return (links, query, bit, dest, start, values), pool


def trace(visible, pool, truth, newest):
    links, query, bit, dest, start, values = visible
    ids = endpoints(truth, pool)
    edge = ids[links]
    batch = np.arange(len(start))
    here = start
    path, slots = [], []
    for q, b in zip(query.T, bit.T, strict=True):
        matches = edge[batch, here] == ids[q, None]
        assert matches.any(1).all()
        slot = np.where(
            b == newest,
            matches.shape[1] - 1 - matches[:, ::-1].argmax(1),
            matches.argmax(1),
        )
        here = dest[batch, here, slot]
        path.append(here)
        slots.append(slot)
    return np.stack(path, 1), np.stack(slots, 1), values[batch, here]


def examples(truth, seed, newest, *, curriculum=False):
    rng = np.random.default_rng(seed + 1)
    examples_by_length = []
    schedule = ((1, 300), (2, 150), (3, 150)) if curriculum else ((2, 300), (3, 300))
    for length, batches in schedule:
        visible, pool = draw(rng, truth, batches * 128, 6, 10, length)
        answer = trace(visible, pool, truth, newest)[-1]
        examples_by_length.append(
            tuple(
                torch.as_tensor(a).reshape(batches, 128, *a.shape[1:]).cuda()
                for a in (*visible, answer)
            )
        )
    return examples_by_length


def transition_probabilities(logits, decision):
    """Mass of each selected record. Missing mass is an absorbing failed route."""
    recent = last_match(logits)[..., :-1].exp()
    early = last_match(logits.flip(-1))[..., :-1].exp().flip(-1)
    return torch.lerp(early, recent, decision.sigmoid()[..., None, None])


def loss(model, choice, words, batch, *, conditional=False):
    links, query, bit, dest, start, values, answer = batch
    n = links.shape[1]
    states = model.encode(words)
    logits = model.logits(states @ states.T)
    scores = logits[query[:, :, None, None], links[:, None]]
    mass = transition_probabilities(scores, choice[bit])
    if conditional:
        mass = mass / mass.sum(-1, keepdim=True).clamp_min(1e-30)
    cur = torch.zeros_like(values, dtype=mass.dtype).scatter_(1, start[:, None], 1.0)
    for weights in mass.unbind(1):
        jumps = (cur[..., None] * weights).flatten(1)
        cur = torch.zeros_like(cur).scatter_add_(1, dest.flatten(1), jumps)
    prob = (cur * (values == answer[:, None])).sum(1)
    assert cur.size(1) == n
    return -prob.clamp_min(1e-35).log().mean()


def train(data, seed, view, *, conditional=False):
    torch.manual_seed(seed)
    model = AddressModel(4, view).cuda()
    choice = nn.Parameter(torch.zeros(2, device="cuda"))
    opt = torch.optim.AdamW([*model.parameters(), choice], lr=0.035, weight_decay=0)
    words = vocabulary(4, 4)[1:].cuda()
    history = []
    early = {}
    for i in range(600):
        if len(data) == 3:
            level = 0 if i < 300 else (1 if i < 450 else 2)
            batch = tuple(t[i - (0, 300, 450)[level]] for t in data[level])
        else:
            batch = tuple(t[i // 2] for t in data[i % 2])
        opt.param_groups[0]["lr"] = (
            0.001 + 0.034 * (1 + math.cos(math.pi * i / 600)) / 2
        )
        opt.zero_grad(set_to_none=True)
        objective = loss(model, choice, words, batch, conditional=conditional)
        objective.backward()
        opt.step()
        if i == 299 and len(data) == 3:
            early = {"early": {"decision": choice.tolist(), **export(model)}}
        if i in (0, 1, 98, 99, 298, 299, 598, 599):
            history.append([i + 1, objective.item(), choice.sigmoid().tolist()])
    if not all(torch.isfinite(p).all() for p in [*model.parameters(), choice]):
        raise FloatingPointError("nonfinite checkpoint")
    return {
        "history": history,
        "decision": choice.tolist(),
        **export(model.eval()),
        **early,
    }


FRESH = (3691, 3701, 3719)
CURRICULUM = (3761, 3779, 3793)


def run(output, conditional=False, fresh=False, views=VIEWS, curriculum=False):
    if curriculum and (not conditional or fresh):
        raise ValueError("curriculum requires --conditional and uses separate seeds")
    if fresh and not conditional:
        raise ValueError("fresh seeds are reserved for conditional confirmation")
    seeds = CURRICULUM if curriculum else (FRESH if fresh else SEEDS)
    artifact = {
        "environment": environment(),
        "plan": digest(Path(__file__).with_name("PATH_PROTOCOL.md")),
        "conditional": conditional,
        "fresh": fresh,
        "views": list(views),
        "rows": [],
    }
    if conditional:
        artifact["conditioning_plan"] = digest(
            Path(__file__).with_name("PATH_CONDITIONING.md")
        )
    if curriculum:
        artifact["curriculum_plan"] = digest(
            Path(__file__).with_name("PATH_CURRICULUM.md")
        )
    for wi, world in enumerate(WORLDS):
        for si, seed in enumerate(seeds):
            data = examples(
                law(world, seed), seed, (wi + si) % 2, curriculum=curriculum
            )
            for view in views:
                row = train(data, seed + 2, view, conditional=conditional)
                print(
                    world,
                    seed,
                    view,
                    row["history"][-1],
                    row["compiled"].get("refusal", "accepted"),
                    flush=True,
                )
                artifact["rows"].append(dict(world=world, seed=seed, view=view, **row))
            del data
    with output.open("x") as f:
        json.dump(artifact, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--conditional", action="store_true")
    parser.add_argument("--curriculum", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--views", nargs="+", choices=VIEWS, default=VIEWS)
    args = parser.parse_args()
    run(args.output, args.conditional, args.fresh, args.views, args.curriculum)

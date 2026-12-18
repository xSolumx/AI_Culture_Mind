"""Learn address equality and an unknown symbol-to-read-direction mapping jointly."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .audit import mapping, pairs, reference
from .cohort import WORLDS, digest, environment, export
from .compiler import lookup
from .followup import recover
from .model import AddressModel, last_match
from .replay import replay
from .world import endpoints, episodes, law

SEEDS = (3511, 3527, 3547)


def task(truth, seed, newest_symbol):
    x, v, newest = episodes(truth, seed + 1, 400, 256)
    ids = endpoints(truth, x.numpy())
    oldest = np.full(ids.shape[:2], -1, dtype=np.int64)
    for i in reversed(range(v.size(-1))):
        oldest = np.where(ids[..., i] == ids[..., -1], v[..., i].numpy(), oldest)
    bit = torch.from_numpy(
        np.random.default_rng(seed + 3).integers(2, size=newest.shape)
    )
    y = torch.where(bit == newest_symbol, newest, torch.from_numpy(oldest))
    return x, v, bit, y


def objective(logits, decision, v, y, *, hide_missing=False):
    # Reorder the oldest-first scan probabilities back to original write positions.
    rev = last_match(logits.flip(-1))
    rev = torch.cat([rev[..., :-1].flip(-1), rev[..., -1:]], -1)
    prob = torch.logaddexp(
        last_match(logits) + F.logsigmoid(decision[:, None]),
        rev + F.logsigmoid(-decision[:, None]),
    )
    wrong = F.pad(v, (0, 1), value=-1) != y[:, None]
    losses = -prob.masked_fill(wrong, -torch.inf).logsumexp(-1)
    if hide_missing:
        present = y != -1
        return (losses * present).sum() / present.sum().clamp_min(1)
    return losses.mean()


def learn(data, seed, *, hide_missing=False, view="spin"):
    torch.manual_seed(seed)
    model = AddressModel(4, view).cuda()
    choice = torch.nn.Parameter(torch.zeros(2, device="cuda"))
    opt = torch.optim.AdamW([*model.parameters(), choice], lr=0.045, weight_decay=0)
    trace = []
    for i, (x, v, b, y) in enumerate(zip(*(t.cuda() for t in data), strict=True)):
        opt.param_groups[0]["lr"] = (
            0.001 + 0.044 * (1 + math.cos(math.pi * i / 400)) / 2
        )
        opt.zero_grad(set_to_none=True)
        loss = objective(model(x), choice[b], v, y, hide_missing=hide_missing)
        loss.backward()
        opt.step()
        if i in (0, 100, 200, 399):
            trace.append([i + 1, loss.item(), choice.sigmoid().tolist()])
    if not all(torch.isfinite(p).all() for p in [*model.parameters(), choice]):
        raise FloatingPointError("nonfinite checkpoint")
    return model.eval(), choice.detach().cpu(), trace


def orient(x, mask):
    """Reverse completed writes only, never move the query into the past."""
    past = x[..., :-1, :]
    return torch.cat(
        [torch.where(mask[..., None, None], past, past.flip(-2)), x[..., -1:, :]], -2
    )


def select(model, choice, data):
    x, v, b, y = data
    forward = choice[b] > 0
    ordered = orient(x, forward), torch.where(forward[..., None], v, v.flip(-1)), y
    options = recover(model)
    winner, reports = replay(options, ordered)
    return options, winner, reports


def evaluate(candidate, truth, newest_symbol, choice, seed):
    if candidate is None or "refusal" in candidate:
        return {"pass": False, "refused": True}
    t = np.asarray(candidate["transitions"])
    exact = mapping(t, truth) is not None
    results = {}
    for length in (63, 4096):
        words, names, values = pairs(truth, seed, length)
        ids = endpoints(truth, words)
        expected = np.stack(
            [
                reference(names, ids, values),
                reference(
                    np.concatenate([names[:, -2::-1], names[:, -1:]], 1),
                    np.concatenate([ids[:, -2::-1], ids[:, -1:]], 1),
                    values[:, ::-1],
                ),
            ]
        )
        if int((expected[0] != expected[1]).sum()) != 32:
            raise ValueError("expected 32 distinct read directions")
        state = np.zeros(words.shape[:-1], dtype=np.int64)
        for token in np.moveaxis(words, -1, 0):
            state = t[state, token]
        ns, ks, vs = [torch.tensor(a, device="cuda") for a in (names, state, values)]
        reads = []
        for direction in (True, False):
            mask = torch.full((len(ns),), direction, device="cuda")
            reads.append(
                lookup(
                    orient(ns, mask),
                    orient(ks[..., None], mask).squeeze(-1),
                    vs if direction else vs.flip(-1),
                )
                .cpu()
                .numpy()
            )
        target = expected[[newest_symbol, 1 - newest_symbol]]
        pred = np.stack([reads[int(z <= 0)] for z in choice])
        different = target[0] != target[1]
        results[length] = {
            "correct": int((pred == target).sum()),
            "direction_pairs": int(
                (pred[:, different] == target[:, different]).all(0).sum()
            ),
            "always_newest": int((reads[0] == target).sum()),
            "always_oldest": int((reads[1] == target).sum()),
        }
    meanings = (choice > 0).tolist() == [newest_symbol == 0, newest_symbol == 1]
    return {
        "pass": exact
        and meanings
        and all(r["correct"] == 192 for r in results.values()),
        "graph": exact,
        "meanings": meanings,
        "scores": results,
    }


def run(output):
    saved = {
        "environment": environment(),
        "plan": digest(Path(__file__).with_name("ORDER_PROTOCOL.md")),
        "rows": [],
    }
    for wi, world in enumerate(WORLDS):
        for si, seed in enumerate(SEEDS):
            truth = law(world, seed)
            newest_symbol = (wi + si) % 2
            data = task(truth, seed, newest_symbol)
            model, choice, trace = learn(data, seed + 2)
            options, winner, reports = select(model, choice, data)
            saved_model = export(model)
            picked = options[winner] if winner is not None else None
            direct = evaluate(picked, truth, newest_symbol, choice, seed)
            overlap = evaluate(
                saved_model["compiled"], truth, newest_symbol, choice, seed
            )
            row = dict(
                world=world,
                seed=seed,
                newest_symbol=newest_symbol,
                trace=trace,
                decision_logits=choice.tolist(),
                options=options,
                winner=winner,
                replay=reports,
                direct=direct,
                overlap=overlap,
                **saved_model,
            )
            print(
                world,
                seed,
                trace[-1],
                newest_symbol,
                reports,
                direct["pass"],
                overlap["pass"],
                flush=True,
            )
            saved["rows"].append(row)
    with output.open("x") as f:
        json.dump(saved, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)

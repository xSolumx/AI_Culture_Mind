"""Only the initial verb is given. Each read must retrieve both arguments of the next one."""

import argparse
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from pure_f4_delta_ssm_v1_3.benchmark_train import _seed_all
from pure_f4_delta_ssm_v1_3.data import tiny_shakespeare_bytes
from pure_f4_delta_ssm_v1_3.lean_quality import environment, write_json
from torch import nn
from torch.nn import functional as F

from .probe import SEEDS, save, words
from .state import accumulate
from .stories import VERBS, VOCAB, Records, lexicon

R = len(VERBS)


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.bind = nn.Sequential(
            nn.Embedding(len(VOCAB), 16),
            nn.Flatten(-2),
            nn.Linear(48, 64),
            nn.SiLU(),
            nn.Linear(64, 5 + 2 * R),
        )

    def forward(self, names, tokens, cast, start, initial, depth, control=""):
        actor, dest, key, gate, action = self.bind(tokens).split([2, 2, R, 1, R], -1)
        pair = (names[..., None] == torch.arange(cast, device=start.device)).float()
        src, dst = ((x.softmax(-1)[..., None] * pair).sum(2) for x in (actor, dest))
        write = (
            src[..., None] * key.softmax(-1).unsqueeze(-2) * gate.sigmoid()[..., None]
        ).flatten(2)
        if control == "shuffle":
            # A bijection of records of odd or even length, with no fixed points.
            action = action.roll(1, 1)
        joint = (dst[..., None] * action.softmax(-1).unsqueeze(-2)).flatten(2)
        # Unwritten mass goes to an extra sink, never a real person.
        memory = accumulate(write, F.pad(joint, (0, 1)))
        sink = (torch.arange(cast * R + 1, device=start.device) == cast * R).float()
        memory = torch.cat([memory, sink.expand(len(start), 1, -1)], 1)
        first = (initial[:, None] == torch.arange(R, device=start.device)).float()
        current = (
            start[:, None] * R + initial[:, None]
            == torch.arange(cast * R + 1, device=start.device)
        ).float()
        trace = []
        for _ in range(depth):
            current = (current[:, None] @ memory).squeeze(1)
            live = current[:, :-1].unflatten(1, (cast, R))
            trace.append(live)
            if control == "fixed":
                reset = (live.sum(2, keepdim=True) * first[:, None, :]).flatten(1)
                current = torch.cat([reset, current[:, -1:]], 1)
        return torch.stack(trace, 1)


def graphs(rng, n, cast):
    count = cast * R
    base = rng.random((n, count)).argsort(1)
    keys = np.concatenate([base, base[:, : count // 2]], 1)
    keys = np.take_along_axis(keys, rng.random(keys.shape).argsort(1), axis=1)
    src, key = np.divmod(keys, R)
    dst = (src + rng.integers(1, cast, size=keys.shape)) % cast
    return Records(
        src,
        dst,
        key,
        rng.integers(3, size=keys.shape),
        cast,
        rng.integers(cast, size=n),
        rng.integers(R, size=(n, 1)),
    )


def positions(g):
    # Last record at each address. Used exclusively by the simulator.
    rows = np.arange(len(g.start))
    last = np.full((len(rows), g.cast, R), -1)
    np.maximum.at(last, (rows[:, None], g.source, g.verb), np.arange(g.form.shape[1]))
    return rows, last


def oracle(g, depth):
    rows, last = positions(g)
    person, verb = g.start, g.path[:, 0]
    trace = []
    for _ in range(depth):
        where = last[rows, person, verb]
        person = g.target[rows, where]
        verb = (verb + 1 + g.form[rows, where]) % R
        trace.append((person, verb))
    return np.array(trace).transpose(2, 0, 1).copy()


def edit(g, rng):
    # Use an obsolete record for the compensating swap so all other active bindings agree.
    rows, last = positions(g)
    where = last[rows, g.start, g.path[:, 0]]
    inactive = np.ones_like(g.form, dtype=bool)
    inactive[rows[:, None, None], last] = False
    donor = (inactive * rng.random(inactive.shape)).argmax(1)
    a = g.form.copy()
    a[rows, where] = rng.integers(2, size=len(rows))
    a[rows, donor] = 1 - a[rows, where]
    b = a.copy()
    b[rows, donor], b[rows, where] = a[rows, where], a[rows, donor]
    return replace(g, form=a), replace(g, form=b)


def inputs(g, book, depth, device):
    names, tokens, cast, start, first = g.inputs(book, device)
    return names, tokens, cast, start, first[:, 0], depth


@torch.no_grad()
def test_policy(model, book):
    rng = np.random.default_rng(52027)

    def trace(g, depth, control=""):
        out = model(*inputs(g, book, depth, "cuda"), control=control)
        return (
            torch.stack([out.sum(3).argmax(2), out.sum(2).argmax(2)], 2).cpu().numpy()
        )

    graphs_report = {}
    for depth in (1, 2, 3, 6, 12, 24):
        g = graphs(rng, 512, 14)
        y = oracle(g, depth)
        answer = trace(g, depth)
        equal = answer == y
        row = {
            "n": len(y),
            "correct": int(equal[:, -1, 0].sum()),
            "person_trace": int(equal[:, :, 0].all(1).sum()),
            "joint_trace": int(equal.all((1, 2)).sum()),
        }
        for control in ("fixed", "shuffle"):
            row[control] = int(
                (trace(g, depth, control)[:, -1, 0] == y[:, -1, 0]).sum()
            )
        graphs_report[str(depth)] = row
    pairs = {}
    for depth in (2, 3, 6, 12, 24):
        a, b = edit(graphs(rng, 512, 14), rng)
        x, y = oracle(a, depth), oracle(b, depth)
        changed = x[:, -1, 0] != y[:, -1, 0]
        pa, pb = trace(a, depth), trace(b, depth)
        correct = (pa[:, -1, 0] == x[:, -1, 0]) & (pb[:, -1, 0] == y[:, -1, 0])
        pairs[str(depth)] = {
            "n": len(x),
            "changed": int(changed.sum()),
            "both_changed": int(correct[changed].sum()),
            "both_unchanged": int(correct[~changed].sum()),
        }
        if depth == 3:
            i = int(np.flatnonzero(changed)[0])

            def show(g, p, i=i, depth=depth, a=a, b=b):
                names, tokens = g.surface(book)
                return {
                    "utterances": [
                        [
                            int(j),
                            int(names[i, j, 0]),
                            int(names[i, j, 1]),
                            words(tokens[i, j]),
                        ]
                        for j in np.flatnonzero(a.form[i] != b.form[i])
                    ],
                    "trace": p[i].tolist(),
                    "gold": oracle(g, depth)[i].tolist(),
                }

            example = {
                "start": [int(a.start[i]), int(a.path[i, 0])],
                "a": show(a, pa),
                "b": show(b, pb),
            }
    return {"graphs": graphs_report, "pairs": pairs, "example": example}


def restrict(g):
    return replace(g, form=np.where(g.form == g.verb % 2, 1 - g.form, g.form))


def run(folder, holdout=False, operator=None):
    env = environment()
    text, sha = tiny_shakespeare_bytes("train", offline=True)
    book = lexicon(bytes(text.tolist()))
    folder.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        _seed_all(seed)
        rng = np.random.default_rng(seed)
        model = Policy()
        if operator:
            from .shared import Shared

            model.bind = Shared(operator)
        model = model.cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        curve = []
        start = time.monotonic()
        for step in range(900):
            depth = 1 + step % 3
            g = graphs(rng, 64, 7)
            if holdout:
                g = restrict(g)
            answer = torch.as_tensor(oracle(g, depth)[:, -1, 0], device="cuda")
            out = model(*inputs(g, book, depth, "cuda"))[:, -1].sum(-1)
            loss = -out.gather(1, answer[:, None]).clamp_min(1e-15).log().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step in (2, 29, 89, 224, 449, 899):
                curve.append(
                    [
                        step + 1,
                        float(loss.detach()),
                        float((out.argmax(1) == answer).float().mean()),
                    ]
                )
        name = f"holdout_{seed}" if holdout else f"policy_{seed}"
        if operator:
            name = f"{operator}_{seed}"
        meta = {
            "seed": seed,
            "environment": env,
            "train_sha256": sha,
            "steps": step + 1,
            "curve": curve,
            "seconds": time.monotonic() - start,
            "params": sum(p.numel() for p in model.parameters()),
            "sha256": save(folder, name, model),
        }
        if holdout:
            write_json(folder / (name + ".json"), meta)
            print(name, curve[-1], flush=True)
            continue
        report = test_policy(model.eval(), book)
        print(
            name, curve[-1], report["graphs"]["24"], report["pairs"]["24"], flush=True
        )
        write_json(folder / (name + ".json"), meta | report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--holdout", action="store_true")
    run(**vars(p.parse_args()))

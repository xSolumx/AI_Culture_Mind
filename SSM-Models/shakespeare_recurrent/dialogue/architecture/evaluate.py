"""Paired interventions. All inference calls are causal except the labelled latent scoring."""

import json
import math
import sys
from pathlib import Path

import torch
from pure_f4_delta_ssm_v1_3.benchmark_train import _file_sha256
from pure_f4_delta_ssm_v1_3.lean_quality import environment, write_json

from ...train import SEEDS
from ..memory import encode
from ..plan.model import ARMS, DIM, WINDOW, contexts, pooled, transform
from ..plan.score import index, system
from ..trust.gate import predict
from .corpus import plays
from .train import PLAN, load


def perturb(x):
    last = torch.zeros_like(x)
    last[:, -1] = x[:, -1]
    meta = x.clone()
    meta[:, :, :DIM] = 0
    # Zero rows are padding. The GRU explicitly skips those rows.
    reverse = x.clone()
    reverse[:, :-1] = x[:, :-1].flip(1)
    return {"last": last, "reverse": reverse, "meta": meta}


def flip(t):
    if len(t) % 2:
        raise ValueError("need complete assignments")
    return t.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)


def compact(values):
    # Each row stores mean genuine loss and difference (swapped sum minus genuine sum).
    v = values.double().reshape(-1, 2, 2)
    genuine = v[:, :, 0]
    margin = (v[:, :, 1] - genuine).sum(1)
    return [
        [round(x, 8), round(y, 8)]
        for x, y in zip(genuine.mean(1).tolist(), margin.tolist(), strict=True)
    ]


def label_masks(tokens, valid):
    alpha = (tokens >= 65) & (tokens <= 90) | (tokens >= 97) & (tokens <= 122)
    word = alpha[:, WINDOW:]
    start = word & ~alpha[:, WINDOW - 1 : -1]
    return {
        "initial": valid & start,
        "internal": valid & word & ~start,
        "other": valid & ~word,
    }


@torch.inference_mode()
def evaluate(sys, ctrl, text, body, groups):
    (model, policy, key, error), w, arms, stats = sys
    ids = sorted({i for g in groups.values() for case in g for i in case[::2]})
    lookup = {i: j for j, i in enumerate(ids)}
    past = contexts(model, [text[i - WINDOW : i] for i in ids], stats)
    full = transform(pooled(model, [body[i] for i in ids]), stats)
    front = transform(pooled(model, [body[i][:64] for i in ids]), stats)
    plans = {k: net(past, ARMS[k][0]) for k, net in arms.items()}
    j = arms["jepa3"]
    plans.update({k: j(x, 3) for k, x in perturb(past).items()})
    plans["mean"] = ctrl["mean"].expand(len(ids), -1)
    plans["constant"] = ctrl["constant"](torch.zeros_like(past), 3)
    result = {}
    for name, group in groups.items():
        triples = list(index(group, True))
        src = torch.tensor([lookup[b] for _, b, _ in triples], device="cuda")
        dst = torch.tensor([lookup[a] for a, _, _ in triples], device="cuda")
        latent = {}
        for k in ("jepa1", "jepa3", "last", "reverse", "meta"):
            for label, target in (("whole", full), ("opening", front)):
                scores = (plans[k][src] * target[dst]).sum(1)
                latent[k + "_" + label] = compact(-scores)
        blocks = {}
        totals = {}
        for first in range(0, len(triples), 24):
            batch = triples[first : first + 24]
            nums = torch.tensor([n for _, _, n in batch], device="cuda")
            tokens = torch.tensor(
                [
                    list(text[b - WINDOW : b] + body[a][:n]) + [0] * (64 - n)
                    for a, b, n in batch
                ],
                device="cuda",
            )
            x = tokens[:, :-1]
            y = tokens[:, WINDOW:]
            keep = torch.arange(64, device="cuda")[None] < nums[:, None]
            splits = label_masks(tokens, keep)
            active = src[first : first + len(batch)]
            h, bare, exact, _ = encode(model, x, policy)
            p = key.read(h, x, bare, exact)
            offset = WINDOW - 1
            e = error.read(h, x, p, start=offset)
            bank = h[:, :offset]
            vals = x[:, 1:WINDOW]
            h, bare, exact, p = (v[:, offset:] for v in (h, bare, exact, p))
            trust = predict(bare, p, e, w)

            def collect(
                k,
                z,
                y=y,
                blocks=blocks,
                keep=keep,
                nums=nums,
                totals=totals,
                splits=splits,
            ):
                loss = -z.gather(-1, y[:, :, None]).squeeze(-1) / math.log(2)
                blocks.setdefault(k, []).append((loss * keep).sum(1) / nums)
                if k in (
                    "bare",
                    "constant",
                    "fixed",
                    "adaptive",
                    "jepa3",
                    "trust",
                    "mean",
                ):
                    totals.setdefault(k, []).append(
                        torch.stack(
                            [
                                (loss[::2] * mask[::2]).double().sum()
                                for mask in splits.values()
                            ]
                        )
                    )

            totals.setdefault("counts", []).append(
                torch.stack([mask[::2].sum() for mask in splits.values()])
            )
            for k, z in zip(
                ("bare", "exact", "pointer", "error", "trust"),
                (bare, exact, p, e, trust),
                strict=True,
            ):
                collect(k, z)
            for k, plan in plans.items():
                net = ctrl["constant"] if k == "constant" else arms.get(k, j)
                delta = net.residual(h, plan[active])
                collect(k, (bare + delta).log_softmax(-1))
                if k in ("jepa3", "constant", "mean"):
                    collect("trust_" + k, (trust + delta).log_softmax(-1))
                if k == "jepa3":
                    collect(
                        "wrong_plan",
                        (bare + net.residual(h, plan[flip(active)])).log_softmax(-1),
                    )
            for k in ("fixed", "adaptive"):
                for wrong in (False, True):
                    keys, v = (flip(bank), flip(vals)) if wrong else (bank, vals)
                    delta = ctrl[k](h, keys, v, adaptive=k == "adaptive")
                    collect(
                        ("wrong_" if wrong else "") + k, (bare + delta).log_softmax(-1)
                    )
        result[name] = {
            "latent": latent,
            "language": {k: compact(torch.cat(t)) for k, t in blocks.items()},
            "positions": {k: torch.stack(t).sum(0).tolist() for k, t in totals.items()},
        }
    return result


def run(root, keys, plans, out):
    data = list(plays(out / "source"))
    studies = {k: {**study, "rows": []} for k, _, _, study in data}
    for seed in SEEDS:
        refs = json.loads((PLAN / f"train_{seed}.json").read_text())
        if any(
            _file_sha256(plans / f"{k}_{seed}.pt") != v["sha256"]
            for k, v in refs["arms"].items()
        ):
            raise ValueError("parent changed")
        models = system(root, keys, plans, seed)
        heads = load(out, seed)
        for k, text, body, study in data:
            scores = evaluate(models, heads, text, body, study["cases"])
            studies[k]["rows"].append({"seed": seed, **scores})
            print(seed, k, len(study["cases"]["roles"]), flush=True)
    write_json(out / "audit.json", {"environment": environment(), "studies": studies})


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))

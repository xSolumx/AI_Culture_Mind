"""Full-reply representation diagnostics and byte-level conditional assignments."""

import argparse
import math
from pathlib import Path

import torch
from pure_f4_delta_ssm_v1_3.data import tiny_shakespeare_bytes
from pure_f4_delta_ssm_v1_3.lean_quality import environment, write_json

from ...train import SEEDS
from ..memory import encode
from ..sample import load_models
from ..score import contrasts
from ..trust.gate import predict
from ..trust.study import HERE as TRUST
from ..trust.study import load
from .corpus import bodies, independent
from .model import ARMS, WINDOW, contexts, pooled, transform
from .train import load_planner


def system(root, keys, out, seed):
    models = load_models(root, keys, seed)
    selected, w = load(TRUST / "artifacts", keys, seed)
    arms = {}
    stats = None
    for name in ARMS:
        net, b = load_planner(out, seed, name)
        if stats is not None and not all(
            torch.equal(x, y) for x, y in zip(stats, b, strict=True)
        ):
            raise ValueError("different target transforms")
        stats = b
        arms[name] = net
    return models, w[selected], arms, stats


def index(cases, external):
    # [case, reply, history]. Real then swapped for each reply.
    for case in cases:
        if external:
            a, n, b, m = case
            yield from ((a, a, n), (a, b, n), (b, b, m), (b, a, m))
        else:
            a, b, n = case
            yield from ((a, a, n), (a, b, n))


def metric(values, external):
    a = values.double().view(-1, 2 if external else 1, 2)
    diff = (a[:, :, 1] - a[:, :, 0]).sum(1)
    return {
        "wins": int((diff > 0).sum()),
        "n": len(a),
        "margin": float(diff.mean()),
        "real": float(a[:, :, 0].mean()),
        "delta": diff.tolist(),
    }


@torch.inference_mode()
def evaluate(system, text, groups, external):
    (model, policy, key, error), w, arms, stats = system
    body = bodies(text)
    ids = sorted(
        {
            v
            for group in groups.values()
            for a, b, _ in index(group, external)
            for v in (a, b)
        }
    )
    location = {v: i for i, v in enumerate(ids)}
    targets = transform(pooled(model, [body[i] for i in ids]), stats)
    past = contexts(model, [text[i - WINDOW : i] for i in ids], stats)
    plans = {name: m(past, ARMS[name][0]) for name, m in arms.items()}
    # Keep adjacent real and swapped rows even when groups share a reply.
    triples = [t for group in groups.values() for t in index(group, external)]
    values = {}
    for first in range(0, len(triples), 32):
        batch = triples[first : first + 32]
        if any(len(body[a]) < n for a, _, n in batch):
            raise ValueError("truncated reply")
        tokens = torch.tensor(
            [
                list(text[b - WINDOW : b] + body[a][:n]) + [0] * (64 - n)
                for a, b, n in batch
            ],
            device="cuda",
        )
        lengths = torch.tensor([n for _, _, n in batch], device="cuda")
        x, y = tokens[:, :-1], tokens[:, WINDOW:]
        h, base, exact, _ = encode(model, x, policy)
        p = key.read(h, x, base, exact)
        e = error.read(h, x, p, start=WINDOW - 1)
        h, base, p = (u[:, WINDOW - 1 :] for u in (h, base, p))
        trust = predict(base, p, e, w)
        mask = torch.arange(64, device="cuda")[None, :] < lengths[:, None]

        def record(k, lp, y=y, mask=mask, lengths=lengths):
            byte = -lp.gather(-1, y[..., None]).squeeze(-1) / math.log(2)
            values.setdefault(k, []).append((byte * mask).sum(-1) / lengths)

        record("bare", base)
        record("trust", trust)
        hist = torch.tensor([location[b] for _, b, _ in batch], device="cuda")
        for k, m in arms.items():
            res = m.residual(h, plans[k][hist])
            record(k, (base + res).log_softmax(-1))
            record("trust_" + k, (trust + res).log_softmax(-1))
            # Swap only the conditioning plan, holding text and hidden states fixed.
            wrong = plans[k][hist.view(-1, 2).flip(1).flatten()]
            record("swap_" + k, (base + m.residual(h, wrong)).log_softmax(-1))
    values = {k: torch.cat(v).cpu() for k, v in values.items()}
    result = {}
    offset = 0
    for name, group in groups.items():
        positions = list(index(group, external))
        idx = slice(offset, offset + len(positions))
        offset += len(positions)
        lang = {k: metric(v[idx], external) for k, v in values.items()}
        latent = {}
        for k, z in plans.items():
            sim = (
                z[[location[b] for _, b, _ in positions]]
                * targets[[location[a] for a, _, _ in positions]]
            ).sum(-1)
            r = metric(-sim, external)
            r["cos"] = -r.pop("real")
            latent[k] = r
        result[name] = {"language": lang, "latent": latent}
    return result


def run(root, keys, out):
    env = environment()
    pieces = [
        tiny_shakespeare_bytes(k, offline=True)[0]
        for k in ("train", "validation", "test")
    ]
    test = bytes(pieces[-1].tolist())
    corpus = [("tiny", test, {"original": contrasts(test)}, {})]
    corpus.extend(independent(out / "source", bytes(torch.cat(pieces).tolist())))
    result = {
        k: {"cases": groups, "meta": meta, "rows": []} for k, _, groups, meta in corpus
    }
    for seed in SEEDS:
        s = system(root, keys, out, seed)
        for name, text, groups, _ in corpus:
            scores = evaluate(s, text, groups, name != "tiny")
            result[name]["rows"].append({"seed": seed, **scores})
            main = scores[next(iter(groups))]
            print(
                seed,
                name,
                [
                    (k, round(v["real"], 5), v["wins"])
                    for k, v in main["language"].items()
                    if k in ("bare", *ARMS)
                ],
                flush=True,
            )
    write_json(out / "score.json", {"environment": env, "studies": result})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "keys", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    run(args.root, args.keys, args.out)

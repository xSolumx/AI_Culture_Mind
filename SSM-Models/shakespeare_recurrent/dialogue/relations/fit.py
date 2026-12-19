"""Matched real-speech fits with no synthetic updates or plan features."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from pure_f4_delta_ssm_v1_3.benchmark_train import _seed_all
from pure_f4_delta_ssm_v1_3.lean_quality import environment, write_json
from torch.nn import functional as F

from .exchange import Exchange
from .probe import SEEDS, save
from .speech import load

ARMS = {
    "local": (0, True),
    "one": (1, True),
    "three": (3, True),
    "no_words": (3, False),
}
INTERVENTIONS = ("reset", "reset_person", "reset_content", "rotate", "rotate_edges")
EXTRA = {
    "names_local": (0, False, True),
    "names_three": (3, False, True),
    "route_one": (1, False, True, True),
    "route_three": (3, False, True, True),
}


def interventions(name):
    if name == "anchor":
        return ("reset_content",)
    if name == "three":
        return INTERVENTIONS
    if name == "route_three":
        return ("no_route", "erase_names", "reset", "reset_content", "reset_person")
    return ("erase_names",) if name in EXTRA else ()


@torch.no_grad()
def score(net, dev, interventions):
    net.eval()
    results = {}
    for play, (batch, spans) in dev.items():
        target = batch.answer
        hard = batch.hard()
        guesses = batch.speakers[:, -2]
        metrics = {}
        for label in ("intact", *interventions):
            logits = torch.cat(
                [
                    net(*batch.subset(slice(i, i + 128)).inputs(), intervention=label)
                    for i in range(0, len(target), 128)
                ]
            )
            correct = logits.argmax(1) == target
            bits = F.cross_entropy(logits, target, reduction="none") / np.log(2)
            raw = torch.stack([correct, hard & correct, bits], 1).double().cpu().numpy()
            metrics[label] = [
                row.tolist()
                for row in np.add.reduceat(raw, np.cumsum([0] + spans[:-1]), axis=0)
            ]
        results[play] = {
            "sizes": spans,
            "hard": [int(h.sum()) for h in hard.split(spans)],
            "two_back": int((guesses == target).sum()),
            "metrics": metrics,
        }
    return results


def train(folder, source, extra=False, names_one=False, anchor=False):
    env = environment()
    folder.mkdir(parents=True, exist_ok=True)
    training, dev, vocab, sha = load(source, "cuda")
    if not (folder / "vocab.json").exists():
        write_json(folder / "vocab.json", {k.decode(): v for k, v in vocab.items()})
    arms = {"names_one": (1, False, True)} if names_one else (EXTRA if extra else ARMS)
    if anchor:
        arms = {"anchor": (3, False, True, False, True)}
    for seed in SEEDS:
        for name, config in arms.items():
            _seed_all(seed)
            model = Exchange(len(vocab) + 2, *config).cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.03)
            rng = torch.Generator(device="cuda").manual_seed(seed)
            curve = []
            start = time.monotonic()
            for epoch in range(8):
                losses = []
                order = torch.randperm(
                    len(training.answer), device="cuda", generator=rng
                )
                for idx in order.split(96):
                    batch = training.subset(idx)
                    loss = F.cross_entropy(model(*batch.inputs()), batch.answer)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    losses.append(loss.detach() * len(idx))
                curve.append(float(torch.stack(losses).sum() / len(order) / np.log(2)))
            elapsed = time.monotonic() - start
            key = f"{name}_{seed}"
            state = {
                "seed": seed,
                "arm": name,
                "environment": env,
                "train_sha256": sha,
                "params": sum(p.numel() for p in model.parameters()),
                "vocab": len(vocab),
                "examples": len(order),
                "curve": curve,
                "seconds": elapsed,
                "sha256": save(folder, key, model),
            }
            state["scores"] = score(model, dev, interventions(name))
            write_json(folder / (key + ".json"), state)
            rows = np.vstack([v["metrics"]["intact"] for v in state["scores"].values()])
            print(key, elapsed, curve[-1], rows.sum(0), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("--extra", action="store_true")
    args = p.parse_args()
    train(args.folder, args.source, args.extra)

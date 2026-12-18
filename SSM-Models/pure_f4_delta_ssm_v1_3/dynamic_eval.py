"""Train a shared copy policy on frozen compact models and audit out-of-set transfer."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F

from .benchmark_train import _file_sha256, _seed_all
from .data import tiny_shakespeare_bytes
from .delta_demo import load
from .dynamic_keys import DynamicDeltaLM, discover
from .dynamic_train import DEEP, FRESH, MAMBA, build
from .lean_history import LENGTHS
from .lean_quality import ROOT, SEEDS, batches, configuration, environment, revision, write_json
from .model import ExceptionalDeltaConfig, ExceptionalDeltaLM, parameter_count


def episodes(rng, length, live, width, *, unseen, batch=32):
    """Draw disjoint keys and values without replacement. Filler may repeat.

    For width two all keys in an episode share the same terminal byte.
    The byte before a key and its query is drawn independently from filler.
    """
    if (width not in (1, 2) or not 2 <= live <= 8 or batch % 2
            or length < (live + 1) * 6 + width + 1):
        raise ValueError("invalid episode dimensions")
    x = torch.randint(32, 64, (batch, length), generator=rng)
    take = lambda k: torch.rand(batch, 24, generator=rng).argsort(1)[:, :k]
    keys = take(live) + (160 if unseen else 1)
    values = take(live + 1) + (192 if unseen else 128)
    suffix = torch.randint(8, (batch,), generator=rng) + (232 if unseen else 72)
    rows = torch.arange(batch)
    changed = torch.randint(live, (batch,), generator=rng)
    overwrite = torch.randperm(batch, generator=rng) < batch // 2
    neighbour = (changed + torch.randint(1, live, (batch,), generator=rng)) % live
    query = torch.where(overwrite, changed, neighbour)
    labels = torch.where(overwrite, values[:, -1], values[rows, query])
    order = torch.cat((keys, keys[rows, changed, None]), 1)
    positions = torch.arange(live + 1) * 6 + torch.randint(1, 4, order.shape, generator=rng)
    x[rows[:, None], positions] = order
    if width == 2:
        x[rows[:, None], positions + 1] = suffix[:, None]
        x[:, -1] = suffix
    x[rows[:, None], positions + width] = values
    x[:, -width] = keys[rows, query]
    return x, labels, overwrite


def policy_examples(model, x, y, *, last):
    with torch.no_grad():
        logits = model.backbone(x)["logits"]
        match = discover(x, alternatives=model.select_length)[0]
        features = model.policy.features(logits, match)
        target = logits.log_softmax(-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
        values = match.alternatives[..., 0] if model.select_length else match.value[..., None]
        record = torch.cat((features, target[..., None], (values == y[..., None]).float()), -1)
        if last:
            return record[:, -1]
        return record[match.length > 0]


def calibrate(model, train, seed):
    """Use only training bytes and length-64 episodes. Never fit the backbone."""
    rng = torch.Generator().manual_seed(seed + 31000)
    text, synth = [], []
    for i in range(24):
        starts = torch.randint(len(train) - 129, (32,), generator=rng)
        xy = train[starts[:, None] + torch.arange(129)].cuda()
        text.append(policy_examples(model, xy[:, :-1], xy[:, 1:], last=False))
        x, y, _ = episodes(rng, 64, (2, 4, 8)[i % 3], 1 + i % 2, unseen=False)
        synth.append(policy_examples(model, x.cuda(), y[:, None].expand_as(x).cuda(), last=True))
    text, synth = torch.cat(text), torch.cat(synth)
    opt = torch.optim.AdamW(model.policy.parameters(), lr=0.012)
    for _ in range(500):
        rows = torch.cat([bank[torch.randint(len(bank), (count,), device="cuda")]
                          for bank, count in ((text, 768), (synth, 48))])
        if model.select_length:
            weights = model.policy.weights(rows[:, :-7])
            copies = weights[:, 1:].masked_fill(rows[:, -6:] == 0, -torch.inf)
            loss = -torch.cat((weights[:, :1] + rows[:, -7:-6], copies), -1).logsumexp(-1).mean()
        else:
            gate = model.policy.network(rows[:, :-2]).squeeze(-1)
            base = rows[:, -2] + F.logsigmoid(-gate)
            loss = -torch.where(rows[:, -1].bool(), torch.logaddexp(base, F.logsigmoid(gate)), base).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return dict(text_targets=24 * 32 * 128, eligible_text=len(text), synthetic_examples=len(synth),
                calibration_updates=500, final_loss=float(loss.detach()))


@torch.inference_mode()
def score_text(model, samples):
    totals = torch.zeros(5, device="cuda", dtype=torch.double)
    digest = hashlib.sha256()
    n = 0
    for x, y in samples:
        digest.update(y.numpy().tobytes())
        x, y = x.cuda(), y.cuda()
        base = model.backbone(x)["logits"]
        match = discover(x, alternatives=model.select_length)[0]
        full = model.policy(base, match)
        hit = (match.length > 0)
        totals += torch.stack((F.cross_entropy(base.flatten(0, 1), y.flatten(), reduction="sum"),
                               F.nll_loss(full.flatten(0, 1), y.flatten(), reduction="sum"),
                               hit.sum(), ((match.value == y) & hit).sum(),
                               (base.argmax(-1) != full.argmax(-1)).sum()))
        n += y.numel()
    a, b, hits, correct, changes = totals.tolist()
    return dict(base_bpb=a / n / math.log(2), integrated_bpb=b / n / math.log(2),
                match_count=int(hits), correct_candidates=int(correct), top_changes=int(changes),
                targets=n, target_sha256=digest.hexdigest())


@torch.inference_mode()
def recall(model, seed, length, live, width, *, repeats=2):
    rng = torch.Generator().manual_seed(50000 + seed + 100 * length + 10 * live + width)
    total = torch.zeros(4, 2, device="cuda", dtype=torch.long)
    digest = hashlib.sha256()
    for _ in range(repeats):
        x, y, overwrite = episodes(rng, length, live, width, unseen=True)
        for t in (x, y, overwrite):
            digest.update(t.numpy().tobytes())
        x, y, overwrite = x.cuda(), y.cuda(), overwrite.cuda()
        # Exact streaming call for the final 32 tokens. Retain only the state.
        states = model(x[:, :-32])["states"]
        tail = model(x[:, -32:], states)
        neural = model.backbone(x[:, -32:], states[:-1])["logits"][:, -1]
        match = tail["match"]
        predictions = (tail["logits"][:, -1].argmax(-1), neural.argmax(-1),
                       match.value[:, -1], discover(x, order=1)[0].value[:, -1])
        for row, pred in enumerate(predictions):
            ok = pred.eq(y)
            total[row, 0] += (ok & overwrite).sum()
            total[row, 1] += (ok & ~overwrite).sum()
    return dict(length=length, live=live, width=width, per_type=16 * repeats,
                examples_sha256=digest.hexdigest(),
                correct=dict(zip(("integrated", "disabled", "lookup", "one_byte"),
                                 total.tolist(), strict=True)))


def load_dynamic(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    model = DynamicDeltaLM(ExceptionalDeltaLM(ExceptionalDeltaConfig(**data["config"])),
                           select_length=data.get("select_length", False))
    model.load_state_dict(data["model"], strict=True)
    return model.eval()


def run(source: Path, output: Path, *, deep=False, select_length=False):
    start, env = revision(), environment()
    train, tr = tiny_shakespeare_bytes("train", offline=True)
    valid, va = tiny_shakespeare_bytes("validation", offline=True)
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for seed in (FRESH if deep else SEEDS):
        if deep:
            path = source / f"{DEEP}_{seed}.pt"
            report = json.loads((source / "paired.json").read_text())
            cell, = [r[DEEP] for r in report["results"] if r[DEEP]["seed"] == seed]
            if _file_sha256(path) != cell["checkpoint_sha256"]:
                raise ValueError("backbone digest changed")
            base = build(DEEP, seed)
            base.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state_dict"])
        else:
            path = source / f"compact_{seed}.pt"
            family, found, base = load(path)
            if family != "compact" or found != seed:
                raise ValueError("wrong compact model")
        _seed_all(seed)
        model = DynamicDeltaLM(base.requires_grad_(False), select_length=select_length).eval().cuda()
        calibration = calibrate(model, train, seed)
        target = output / f"dynamic_{seed}.pt"
        torch.save(dict(model=model.state_dict(), config=asdict(base.config), seed=seed,
                        select_length=select_length), target)
        model = load_dynamic(target).cuda()
        text = score_text(model, batches(configuration(seed, MAMBA), valid))
        print(seed, text, flush=True)
        scores = [recall(model, seed, length, live, width, repeats=4 if length == 4096 else 1)
                  for length in LENGTHS for live in (2, 4, 8) for width in (1, 2)]
        print(seed, "4K", [r["correct"]["integrated"] for r in scores[-6:]], flush=True)
        results.append(dict(seed=seed, calibration=calibration, validation=text, recall=scores,
                            source_sha256=_file_sha256(path), checkpoint_sha256=_file_sha256(target),
                            parameters=parameter_count(model)))
    if start != revision():
        raise RuntimeError("checkout changed")
    write_json(output / "dynamic.json", dict(revision=start, environment=env, results=results,
               train_sha256=tr, validation_sha256=va, deep=deep, select_length=select_length))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--deep", action="store_true")
    parser.add_argument("--select-length", action="store_true")
    args = parser.parse_args()
    run(args.source, args.output, deep=args.deep, select_length=args.select_length)

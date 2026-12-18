"""Train delayed overwrite and retention from final next-token loss only."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch.nn import functional as F

from .benchmark_train import (
    TrainingConfig, _build_model, _file_sha256, _parameter_sha256, _seed_all,
)
from .lean_history import LENGTHS
from .lean_quality import ROOT, environment, revision, write_json
from .model import parameter_count
from .protected_text import ACTIVE, CONTROL

SEEDS = (2819, 2833, 2843)


def examples(batch: int, length: int, rng: torch.Generator):
    """Three randomly placed records in the first 24 positions and one final key.

    Two equiprobable orders, independently chosen updated key, balanced query
    types, three distinct uniform values. No write markers or auxiliary labels.
    """
    if length < 25 or batch % 2:
        raise ValueError("need an even batch and room for three records")
    x = torch.randint(32, 64, (batch, length), generator=rng)
    rows = torch.arange(batch)
    first = torch.randint(2, (batch,), generator=rng)
    changed = torch.randint(2, (batch,), generator=rng)
    keys = torch.stack((first, 1 - first, changed), dim=1)
    values = torch.rand(batch, 8, generator=rng).argsort(dim=1)[:, :3] + 16
    positions = torch.arange(0, 24, 8) + torch.randint(7, (batch, 3), generator=rng)
    x[rows[:, None], positions] = keys + 1
    x[rows[:, None], positions + 1] = values
    overwrite = torch.randperm(batch, generator=rng) < batch // 2
    query = torch.where(overwrite, changed, 1 - changed)
    x[:, -1] = query + 1
    original = values[rows, (first != query).long()]
    y = torch.where(overwrite, values[:, 2], original)
    return x, y, overwrite


@torch.inference_mode()
def evaluate(model, seed: int, length: int, *, copy_only: bool = False):
    model.eval()
    rng = torch.Generator().manual_seed(seed + 100_000 + length)
    correct = torch.zeros(2, 2, device="cuda", dtype=torch.long)
    digest = hashlib.sha256()
    for _ in range(8):
        x, y, overwrite = examples(32, length, rng)
        for t in (x, y, overwrite):
            digest.update(t.numpy().tobytes())
        x, y, overwrite = x.cuda(), y.cuda(), overwrite.cuda()
        # Keep the whole prefix on the aligned chunked path at long lengths.
        states = model(x[:, :-32])["states"]
        states = model(x[:, -32:-1], states)["states"]
        wiped = []
        for index, state in enumerate(states):
            if copy_only and index != len(states) - 1:
                wiped.append(state)
                continue
            memory = state.memory.clone()
            memory[:, -model.config.protected_slots:] = 0
            wiped.append(replace(state, memory=memory))
        for i, cache in enumerate((states, wiped)):
            logits = model(x[:, -1:], cache)["logits"][:, 0]
            hit = logits.argmax(dim=-1) == y
            correct[i, 0] += (hit & overwrite).sum()
            correct[i, 1] += (hit & ~overwrite).sum()
    scores = (correct.double() / 128).tolist()
    return dict(examples_sha256=digest.hexdigest(), per_category=128,
                overwrite=scores[0][0], untouched=scores[0][1],
                wiped_overwrite=scores[1][0], wiped_untouched=scores[1][1])


def passed(row: dict) -> bool:
    metrics = row["scores"]["4096"]
    return all(metrics[k] >= 0.90 and metrics[k] - metrics["wiped_" + k] >= 0.25
               for k in ("overwrite", "untouched"))


def train(seed: int, arm: str, output: Path, *, anneal: bool = False):
    _seed_all(seed)
    cfg = TrainingConfig(
        seed=seed, steps=600, batch_size=32, sequence_length=64, memory_width=8,
        d_model=64, layers=2, channel_mixer="swiglu", readout_mode="vector",
    )
    rng = torch.Generator().manual_seed(seed)
    model = _build_model(arm, cfg).cuda()
    if anneal:
        for block in model.blocks:
            torch.nn.init.constant_(block.binding.admission.bias, -0.75)
    initial = _parameter_sha256(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    losses = {}
    digest = hashlib.sha256()
    for step in range(1, cfg.steps + 1):
        if anneal:
            for block in model.blocks:
                block.binding.relaxation = min(1.0, max(0.0, (500 - step) / 200))
        x, y, _ = examples(cfg.batch_size, cfg.sequence_length, rng)
        digest.update(x.numpy().tobytes())
        digest.update(y.numpy().tobytes())
        optimizer.zero_grad(set_to_none=True)
        logits = model(x.cuda())["logits"][:, -1]
        loss = F.cross_entropy(logits, y.cuda())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 100 == 0:
            losses[step] = float(loss.detach())
    path = output / f"{arm}_{seed}.pt"
    with path.open("xb") as handle:
        torch.save(dict(model=model.state_dict(), config=asdict(cfg), variant=arm), handle)
    row = dict(seed=seed, arm=arm, config=asdict(cfg), parameters=parameter_count(model),
               cache_scalars=model.cache_scalars, training_sha256=digest.hexdigest(),
               initial_sha256=initial, checkpoint_sha256=_file_sha256(path), losses=losses,
               scores={str(length): evaluate(model, seed, length) for length in LENGTHS})
    print(seed, arm, losses[600], row["scores"]["4096"], flush=True)
    return row


@torch.inference_mode()
def admission_rates(seed: int, path: Path):
    """Measure decisions on an independent 128-token batch with true hard routing."""
    data = torch.load(path, weights_only=True, map_location="cpu")
    model = _build_model(ACTIVE, TrainingConfig(**data["config"]))
    model.load_state_dict(data["model"])
    model.cuda().eval()
    x = examples(128, 128, torch.Generator().manual_seed(seed + 200_000))[0].cuda()
    rates = []

    def observe(module, inputs, out):
        gate = out["write_gate"][:, :, 1]
        rates.append(dict(value=float(gate[(x >= 16) & (x < 24)].mean()),
                          filler=float(gate[x >= 32].mean()), query=float(gate[:, -1].mean()),
                          slots=out["write_key"][:, :, 1, 4:].mean((0, 1)).tolist()))

    for block in model.blocks:
        block.binding.register_forward_hook(observe)
    model(x)
    return rates


def continuation(previous: Path, output: Path):
    import json

    start = revision()
    env = environment()
    history = json.loads((previous / "recall.json").read_text(encoding="utf-8"))
    if history["environment"] != env:
        raise RuntimeError("runtime mismatch")
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in SEEDS:
        old, = [r for r in history["results"] if r["seed"] == seed and r["arm"] == ACTIVE]
        name = f"{ACTIVE}_{seed}.pt"
        if _file_sha256(previous / name) != old["checkpoint_sha256"]:
            raise ValueError("baseline checkpoint changed")
        row = train(seed, ACTIVE, output, anneal=True)
        if (old["training_sha256"] != row["training_sha256"] or
                any(old["scores"][k]["examples_sha256"] != metric["examples_sha256"]
                    for k, metric in row["scores"].items())):
            raise ValueError("example drift")
        row["before"] = admission_rates(seed, previous / name)
        row["after"] = admission_rates(seed, output / name)
        results.append(row)
    if revision() != start:
        raise RuntimeError("source drift")
    write_json(output / "continuation.json", dict(
        revision=start, environment=env, results=results, passed=all(map(passed, results)),
        previous_sha256=_file_sha256(previous / "recall.json"),
        sources={n: _file_sha256(ROOT / n) for n in ("protected.py", "protected_recall.py")},
    ))


def run(output: Path):
    start = revision()
    env = environment()
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in SEEDS:
        active, control = (train(seed, arm, output) for arm in (ACTIVE, CONTROL))
        for key in ("training_sha256", "initial_sha256", "parameters", "cache_scalars"):
            if active[key] != control[key]:
                raise ValueError("unmatched comparison")
        for length, score in control["scores"].items():
            if score["examples_sha256"] != active["scores"][length]["examples_sha256"]:
                raise ValueError("evaluation drift")
            if any(score[k] != score["wiped_" + k] for k in ("overwrite", "untouched")):
                raise ValueError("inactive slots changed control")
        results.extend([active, control])
    if revision() != start:
        raise RuntimeError("source drift")
    write_json(output / "recall.json", dict(
        revision=start, environment=env, results=results,
        passed=all(passed(row) for row in results if row["arm"] == ACTIVE),
        sources={name: _file_sha256(ROOT / name) for name in (
            "model.py", "protected.py", "benchmark_train.py", "protected_recall.py",
            "PROTECTED_PROTOCOL.md", "primitive_action_cuda.cu", "scan.py")},
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--continue-from", type=Path)
    args = parser.parse_args()
    if args.continue_from is None:
        run(args.output)
    else:
        continuation(args.continue_from, args.output)

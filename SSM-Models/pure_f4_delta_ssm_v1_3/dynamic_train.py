"""Paired four-row Delta and official Mamba-2 training on fresh byte streams."""

from __future__ import annotations

import argparse
import hashlib
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F

from .benchmark_train import _build_model, _evaluate, _file_sha256, _seed_all
from .data import random_batch, tiny_shakespeare_bytes
from .lean_quality import MAMBA, batches, configuration, environment, revision, write_json
from .model import ExceptionalDeltaConfig, ExceptionalDeltaLM, parameter_count

FRESH = (2903, 2917, 2927)
DEEP = "deep_delta"


def build(arm: str, seed: int):
    if arm == MAMBA:
        return _build_model(MAMBA, configuration(seed, MAMBA))
    if arm != DEEP:
        raise ValueError(arm)
    return ExceptionalDeltaLM(ExceptionalDeltaConfig(
        d_model=144, num_layers=4, memory_width=4, update_rank=1,
        action_geometry="canonical_product", primitive_transport_enabled=False,
        primitive_backend="cuda", local_delta=True, local_read_width=54,
        readout_mode="vector", channel_mixer="swiglu",
    ))


def train_one(seed, arm, train, validation, output, *, harmonic=False):
    _seed_all(seed)
    model = build(arm, seed).cuda()
    cfg = configuration(seed, MAMBA)
    if harmonic:
        from hybrid_memory_v1_4.optimizers import HarmonicMuonAdamW
        opt = HarmonicMuonAdamW(model, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    rng = torch.Generator().manual_seed(seed)
    digest = hashlib.sha256()
    model.train()
    warm = train[:512].reshape(4, 128).cuda()
    model(warm)["logits"].square().mean().backward()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    losses = {}
    for step in range(1, cfg.steps + 1):
        x, y = random_batch(train, batch_size=cfg.batch_size, sequence_length=cfg.sequence_length,
                            generator=rng)
        digest.update(y.numpy().tobytes())
        factor = (step / 40 if step <= 40 else
                  0.55 + 0.45 * math.cos(math.pi * (step - 40) / (cfg.steps - 40)))
        for group in opt.param_groups:
            group["lr"] = cfg.learning_rate * factor
        opt.zero_grad(set_to_none=True)
        logits = model(x.cuda())["logits"]
        loss = F.cross_entropy(logits.flatten(0, 1), y.cuda().flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip, error_if_nonfinite=True)
        opt.step()
        if step % 200 == 0:
            losses[step] = float(loss.detach())
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated()
    score = _evaluate(model, validation, torch.device("cuda")) / math.log(2)
    path = output / f"{arm}_{seed}.pt"
    with path.open("xb") as handle:
        torch.save(dict(arm=arm, seed=seed, state_dict=model.state_dict()), handle)
    result = dict(seed=seed, arm=arm, parameters=parameter_count(model), validation_bpb=score,
                  train_sha256=digest.hexdigest(), seconds=seconds, peak_bytes=peak, losses=losses,
                  config=asdict(model.config) if arm == DEEP else asdict(cfg),
                  optimizer=type(opt).__name__, checkpoint_sha256=_file_sha256(path))
    print(seed, arm, score, seconds, flush=True)
    return result


def run(output: Path, *, harmonic=False):
    start, env = revision(), environment()
    train, tr = tiny_shakespeare_bytes("train", offline=True)
    valid, va = tiny_shakespeare_bytes("validation", offline=True)
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for i, seed in enumerate(FRESH):
        validation = batches(configuration(seed, MAMBA), valid)
        rows = {}
        for arm in ((DEEP, MAMBA) if i % 2 == 0 else (MAMBA, DEEP)):
            print("Training", seed, arm, flush=True)
            rows[arm] = train_one(seed, arm, train, validation, output, harmonic=harmonic)
            write_json(output / f"{arm}_{seed}.json", rows[arm])
        if rows[MAMBA]["train_sha256"] != rows[DEEP]["train_sha256"]:
            raise ValueError("training stream drift")
        results.append(rows)
    if start != revision():
        raise RuntimeError("checkout changed")
    write_json(output / "paired.json", dict(revision=start, environment=env, results=results,
               train_data_sha256=tr, validation_data_sha256=va,
               validation_sha256=[hashlib.sha256(torch.cat([y for _, y in batches(
                   configuration(s, MAMBA), valid)]).numpy().tobytes()).hexdigest() for s in FRESH]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--harmonic", action="store_true")
    args = parser.parse_args()
    run(args.output, harmonic=args.harmonic)

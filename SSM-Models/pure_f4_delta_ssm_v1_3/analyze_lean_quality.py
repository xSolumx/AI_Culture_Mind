"""Verify trained checkpoints and isolate the two effects of each E6 event."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F

from .benchmark_train import TrainingConfig, _build_model, _file_sha256
from .data import random_batch, tiny_shakespeare_bytes
from .lean_quality import (
    ARMS, DEAD, DECAY, FULL, MAMBA, ROOT, SEEDS, batches, check_cell, check_pair,
    configuration, environment, revision, sources, write_json,
)


def compare(scores: dict, left: str, right: str) -> dict:
    differences = [row[left] - row[right] for row in scores.values()]
    if len(differences) != 3 or not all(map(math.isfinite, differences)):
        raise ValueError("three finite paired differences required")
    return dict(mean_bpb=statistics.mean(differences),
                wins=sum(d < 0 for d in differences), differences=differences)


def verdict(scores: dict) -> dict:
    if set(scores) != set(SEEDS) or any(set(row) != set(ARMS) for row in scores.values()):
        raise ValueError("incomplete cohort")
    dead = compare(scores, FULL, DEAD)
    decay = compare(scores, FULL, DECAY)
    mamba = compare(scores, FULL, MAMBA)
    return dict(
        full_minus_dead=dead, full_minus_decay=decay, full_minus_mamba=mamba,
        decay_minus_dead=compare(scores, DECAY, DEAD),
        positive_local_evidence=all(
            d["wins"] >= 2 and d["mean_bpb"] <= -0.005 for d in (dead, decay)
        ),
        quality_beats_mamba2=mamba["wins"] == 3 and mamba["mean_bpb"] <= -0.01,
    )


def target_digest(config: TrainingConfig, stream: torch.Tensor) -> str:
    generator = torch.Generator().manual_seed(config.seed)
    digest = hashlib.sha256()
    for _ in range(config.steps):
        _, y = random_batch(stream, batch_size=config.batch_size,
                            sequence_length=config.sequence_length, generator=generator)
        digest.update(y.numpy().tobytes())
    return digest.hexdigest()


def load_weights(row: dict, config: TrainingConfig) -> dict:
    path = Path(row["checkpoint"])
    if _file_sha256(path) != row["checkpoint_sha256"]:
        raise ValueError(f"checkpoint hash mismatch: {path.name}")
    item = torch.load(path, map_location="cpu", weights_only=True)
    if (item["variant"] != row["name"]
            or TrainingConfig(**item["config"]) != config
            or item["training_target_sha256"] != row["training_target_sha256"]):
        raise ValueError("checkpoint metadata mismatch")
    return item["model"]


def score_check(expected: float, actual: float) -> None:
    if not math.isclose(expected, actual, rel_tol=0, abs_tol=1e-5):
        raise ValueError(f"validation replay mismatch: {expected} vs {actual}")


@torch.no_grad()
def evaluate(
    row: dict, config: TrainingConfig, validation: list, *, suffix: int | None = None
) -> dict:
    """Hold event coordinates fixed even if changing block 1 changes block 2."""
    weights = load_weights(row, config)
    arms = {FULL: (FULL, DECAY, DEAD), DECAY: (DECAY, DEAD)}.get(
        row["name"], (row["name"],)
    )
    models = {}
    for arm in arms:
        model = _build_model(arm, config)
        model.load_state_dict(weights, strict=True)
        models[arm] = model.cuda().eval()
    totals = {arm: 0.0 for arm in arms}
    token_count = 0
    coordinates = {}
    multipliers = [[] for _ in range(config.layers)]
    with ExitStack() as stack:
        if len(arms) > 1:
            for i, block in enumerate(models[arms[0]].blocks):
                def capture(module, inputs, output, index=i):
                    coordinates[index] = output
                stack.enter_context(block.action_controller.register_forward_hook(capture))
                for arm in arms[1:]:
                    controller = models[arm].blocks[i].action_controller
                    stack.enter_context(controller.register_forward_hook(
                        lambda module, inputs, output, index=i: coordinates[index]
                    ))
        for inputs, targets in validation:
            coordinates.clear()
            x, y = inputs.cuda(), targets.cuda()
            logits = {arm: model(x)["logits"] for arm, model in models.items()}
            if len(arms) > 1:
                for i, block in enumerate(models[arms[0]].blocks):
                    theta = coordinates[i] * block.config.action_coordinate_scale
                    bound = block.action.log_operator_norm_bound(theta)
                    multipliers[i].append(torch.exp(-bound).flatten())
                first = models[arms[0]].config.action_event_stride - 1
                for arm in arms[1:]:
                    torch.testing.assert_close(logits[arm][:, :first], logits[arms[0]][:, :first],
                                               rtol=0, atol=0)
            if suffix is not None:
                if suffix < 1 or suffix > y.shape[1]:
                    raise ValueError("invalid scoring suffix")
                y = y[:, -suffix:]
            for arm, prediction in logits.items():
                totals[arm] += float(F.cross_entropy(
                    prediction[:, -y.shape[1]:].flatten(0, 1), y.flatten(), reduction="sum"
                ))
            token_count += y.numel()
    bpb = {key: total / token_count / math.log(2.0) for key, total in totals.items()}
    if suffix is None:
        score_check(row["final_bits_per_byte"], bpb[row["name"]])
    result = dict(bpb=bpb, validation_targets=token_count)
    if len(arms) > 1:
        result["mean_event_multiplier_by_layer"] = [
            float(torch.cat(values).double().mean()) for values in multipliers
        ]
        result["prefix_logits_identical"] = True
    return result


def replay_summary(scores: dict) -> dict:
    return dict(full_minus_decay=compare(scores, FULL, DECAY),
                decay_minus_dead=compare(scores, DECAY, DEAD),
                full_minus_dead=compare(scores, FULL, DEAD))


def analyze(directory: Path) -> dict:
    train, train_sha = tiny_shakespeare_bytes("train", offline=True)
    valid, valid_sha = tiny_shakespeare_bytes("validation", offline=True)
    env = environment()
    start = revision()
    meta = None
    cells = []
    trained, fixed, historical, decay_only = {}, {}, {}, {}
    for seed in SEEDS:
        config = configuration(seed, FULL)
        target_hash = target_digest(config, train)
        validation = batches(config, valid)
        rows = []
        trained[seed] = {}
        for arm in ARMS:
            path = directory / f"{seed}_{arm}.json"
            cell = json.loads(path.read_text(encoding="utf-8"))
            if meta is None:
                meta = cell["metadata"]
                if (meta["sources"] != sources() or meta["environment"] != env
                        or meta["train_sha256"] != train_sha
                        or meta["validation_sha256"] != valid_sha):
                    raise ValueError("different source, runtime or dataset")
            cfg = configuration(seed, arm)
            check_cell(cell, meta, cfg, arm)
            row = cell["row"]
            if row["training_target_sha256"] != target_hash:
                raise ValueError("training stream digest mismatch")
            rows.append(row)
            result = evaluate(row, cfg, validation)
            trained[seed][arm] = row["final_bits_per_byte"]
            if arm == FULL:
                fixed[seed] = result["bpb"]
            if arm == DECAY:
                decay_only[seed] = result["bpb"]
            cells.append(dict(config=asdict(cfg), row=row, replay=result,
                              input=path.name, input_sha256=_file_sha256(path)))
        check_pair(rows)
        if abs(rows[2]["parameters"] / rows[3]["parameters"] - 1) > 0.01:
            raise ValueError("unmatched parameter counts")
    august = []
    for seed in (2677, 2683, 2699):
        path = ROOT / "artifacts" / f"sparse_quality_seed{seed}_sm75_2026-08-26.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        config = TrainingConfig(**report["config"])
        row, = (r for r in report["rows"] if r["name"] == FULL)
        if (config.seed != seed or report["dataset"]["validation_sha256"] != valid_sha
                or row["training_target_sha256"] != target_digest(config, train)):
            raise ValueError("historical run mismatch")
        result = evaluate(row, config, batches(config, valid))
        historical[seed] = result["bpb"]
        august.append(dict(seed=seed, input=path.name, input_sha256=_file_sha256(path),
                           checkpoint_sha256=row["checkpoint_sha256"], replay=result))
    if revision() != start:
        raise RuntimeError("source drift during analysis")
    return dict(
        schema_version=1, analysis_revision=start, training=meta,
        analysis_sha256=_file_sha256(Path(__file__)), cells=cells,
        paired_seeds=list(SEEDS), trained_bpb=trained,
        mean_trained_bpb={arm: statistics.mean(s[arm] for s in trained.values())
                          for arm in ARMS},
        verdict=verdict(trained),
        lean_fixed_weight_diagnostic=replay_summary(fixed),
        exploratory_trained_decay_minus_disabled=compare(decay_only, DECAY, DEAD),
        august_fixed_weight_diagnostic=replay_summary(historical),
        august_checkpoints=august,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = analyze(args.directory)
    write_json(args.output, report)
    print(json.dumps({k: v for k, v in report.items() if k not in (
        "training", "cells", "august_checkpoints"
    )}, indent=2))

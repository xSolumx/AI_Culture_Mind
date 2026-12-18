"""Explore sensitivity to prefix removal and local state survival in trained models."""

from __future__ import annotations

import argparse
import json
import math
from contextlib import ExitStack
from pathlib import Path

import torch

from .analyze_lean_quality import load_weights
from .benchmark_train import _build_model, _file_sha256
from .data import tiny_shakespeare_bytes
from .lean_history import SUFFIX, history_batches
from .lean_quality import (
    ARMS, DEAD, FULL, MAMBA, ROOT, SEEDS, configuration, environment, revision,
    sources, write_json,
)


def ordered_norm(steps: torch.Tensor) -> torch.Tensor:
    """Spectral norm of last @ ... @ first, using a balanced FP64 product."""
    if not steps.shape[1] or steps.shape[1] & (steps.shape[1] - 1):
        raise ValueError("a power of two steps is required")
    matrices = steps.cpu().double()
    while matrices.shape[1] > 1:
        matrices = matrices[:, 1::2] @ matrices[:, ::2]
    return torch.linalg.matrix_norm(matrices[:, 0], ord=2)


def survival(block, features, coordinates, arm):
    # All windows end at the same phase. Before scoring the 128 trailing
    # targets, measure the preceding 128 steps, including four stride events.
    fields = block._control_fields(features, None)
    keep = fields["retention"]
    erase = fields["write_key"].transpose(-1, -2) @ fields["erase_key"]
    left = (torch.eye(keep.shape[-1], device=keep.device) - erase) * keep.unsqueeze(-2)
    plain = keep.cpu().double().prod(dim=1).amax(dim=-1)
    erased = ordered_norm(left)
    effective = erased
    if arm != DEAD:
        theta = coordinates * block.config.action_coordinate_scale
        multiplier = torch.exp(-block.action.log_operator_norm_bound(theta))
        effective = erased * multiplier.cpu().double().prod(dim=1)
        if arm == FULL:
            basis = torch.eye(27, device=theta.device).expand(*theta.shape[:-1], 27, 27)
            right = block.action(basis, theta).transpose(-1, -2)
            # The Frobenius-induced norm of S -> L S R^T is ||L||2 * ||R||2.
            effective = effective * ordered_norm(right)
    return torch.stack((plain, erased, effective), dim=1)


def distance(short, long, targets):
    p = short.double().log_softmax(-1)
    q = long.double().log_softmax(-1)
    tv = 0.5 * (p.exp() - q.exp()).abs().sum(-1)
    absolute_bits = (p - q).abs().gather(-1, targets[..., None]).squeeze(-1) / math.log(2)
    return dict(mean_tv=tv.mean().item(), max_tv=tv.max().item(),
                argmax_flips=int((p.argmax(-1) != q.argmax(-1)).sum()),
                mean_absolute_target_bits=absolute_bits.mean().item())


@torch.inference_mode()
def measure(row, seed, valid):
    arm = row["name"]
    config = configuration(seed, arm)
    model = _build_model(arm, config)
    model.load_state_dict(load_weights(row, config), strict=True)
    model.cuda().eval()
    values = {}
    targets = []
    for length in (128, 256, 4096):
        predictions = []
        layers = [[] for _ in range(config.layers)]
        features, coordinates = {}, {}
        with ExitStack() as stack:
            probe = arm != MAMBA and length == 4096
            if probe:
                for i, block in enumerate(model.blocks):
                    def capture_features(module, inputs, index=i):
                        features[index] = inputs[0][:, -256:-128].clone()

                    def capture_events(module, inputs, output, index=i):
                        coordinates[index] = output[:, -8:-4].clone()

                    stack.enter_context(block.controller.register_forward_pre_hook(capture_features))
                    stack.enter_context(block.action_controller.register_forward_hook(capture_events))
            for x, y in history_batches(valid, length):
                predictions.append(model(x.cuda())["logits"][:, -SUFFIX:].cpu())
                if length == 128:
                    targets.append(y[:, -SUFFIX:])
                if probe:
                    for i, block in enumerate(model.blocks):
                        layers[i].append(survival(block, features[i], coordinates[i], arm))
                    features.clear()
                    coordinates.clear()
        values[length] = torch.cat(predictions)
    labels = torch.cat(targets)
    result = dict(targets=labels.numel(), short_vs_medium=distance(values[128], values[256], labels),
                  medium_vs_long=distance(values[256], values[4096], labels))
    if arm != MAMBA:
        result["survival_by_layer"] = []
        for samples in layers:
            matrix = torch.cat(samples)
            result["survival_by_layer"].append({
                name: dict(mean=float(v.mean()), maximum=float(v.max()))
                for name, v in zip(("retention", "with_erase", "complete"), matrix.T, strict=True)
            })
    return result


def run(source: Path):
    report = json.loads(source.read_text(encoding="utf-8"))
    start = revision()
    valid, digest = tiny_shakespeare_bytes("validation", offline=True)
    env = environment()
    if env != report["training"]["environment"] or digest != report["training"]["validation_sha256"]:
        raise ValueError("runtime or validation data changed")
    rows = {(c["config"]["seed"], c["row"]["name"]): c["row"] for c in report["cells"]}
    if len(rows) != len(report["cells"]) or set(rows) != {(s, a) for s in SEEDS for a in ARMS}:
        raise ValueError("incomplete or duplicate rows")
    results = {}
    for seed in SEEDS:
        results[seed] = {}
        for arm in ARMS:
            result = measure(rows[seed, arm], seed, valid)
            results[seed][arm] = result
            print(seed, arm, result["medium_vs_long"], flush=True)
    if revision() != start:
        raise RuntimeError("source drift during audit")
    return dict(revision=start, environment=env, sources=sources(), input_sha256=_file_sha256(source),
                probe_sha256=_file_sha256(Path(__file__)), validation_sha256=digest,
                status="exploratory fixed-controller 128-step local operator norms and prediction distances",
                results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--report", type=Path,
                        default=ROOT / "artifacts" / "lean_e6_quality_sm75_2026-12-18.json")
    args = parser.parse_args()
    write_json(args.output, run(args.report))

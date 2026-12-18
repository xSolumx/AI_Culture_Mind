"""Exploratory fixed-target history sweep for the saved lean checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import torch

from .analyze_lean_quality import evaluate, load_weights, replay_summary
from .benchmark_train import _build_model, _file_sha256
from .data import tiny_shakespeare_bytes
from .lean_quality import (
    ARMS, FULL, ROOT, SEEDS, batches, configuration, environment, revision,
    sources, write_json,
)

LENGTHS = (128, 256, 512, 1024, 2048, 4096)
SUFFIX = 128


def history_batches(stream: torch.Tensor, length: int):
    # Endpoints span the validation split. Prefixes may overlap. Scored
    # suffixes are disjoint, and the event phase is identical for every L.
    ends = torch.arange(max(LENGTHS), stream.numel(), 512)
    if len(ends) < 4 or length not in LENGTHS:
        raise ValueError("invalid validation stream or history length")
    for group in ends[: len(ends) // 4 * 4].split(4):
        xy = stream[group[:, None] + torch.arange(-length, 1)]
        yield xy[:, :-1], xy[:, 1:]


@torch.inference_mode()
def check_stream(row, cfg, valid):
    model = _build_model(FULL, cfg)
    model.load_state_dict(load_weights(row, cfg), strict=True)
    model.cuda().eval()
    x = valid[:4128].cuda()[None]
    full = model(x)["logits"]
    states, parts = None, []
    for part in (x[:, :4096], *x[:, 4096:].split(1, dim=1)):
        result = model(part, states=states)
        parts.append(result["logits"])
        states = result["states"]
        for state in states:
            for tensor in (state.memory, state.convolution):
                if tensor.untyped_storage().nbytes() != tensor.numel() * tensor.element_size():
                    raise AssertionError("cache pins excess storage")
    streamed = torch.cat(parts, dim=1)
    torch.testing.assert_close(streamed, full, rtol=1e-4, atol=1e-4)
    return float((streamed - full).abs().max())


def run(report_path: Path):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    start = revision()
    env = environment()
    valid, digest = tiny_shakespeare_bytes("validation", offline=True)
    if env != report["training"]["environment"] or digest != report["training"]["validation_sha256"]:
        raise ValueError("runtime or validation data changed")
    cells = report["cells"]
    rows = {(c["config"]["seed"], c["row"]["name"]): c["row"] for c in cells}
    if len(rows) != len(cells) or set(rows) != {(s, a) for s in SEEDS for a in ARMS}:
        raise ValueError("incomplete or duplicate rows")
    for (seed, arm), row in rows.items():
        cfg = configuration(seed, arm)
        evaluate(row, cfg, batches(cfg, valid))  # check original loss after cache fix
    parity = {s: check_stream(rows[s, FULL], configuration(s, FULL), valid) for s in SEEDS}
    runs = {}
    expected = None
    for length in LENGTHS:
        samples = list(history_batches(valid, length))
        target = torch.cat([y[:, -SUFFIX:] for _, y in samples])
        sha = hashlib.sha256(target.numpy().tobytes()).hexdigest()
        if expected is not None and sha != expected:
            raise ValueError("suffix target drift")
        expected = sha
        scores, full_replay = {}, {}
        for seed in SEEDS:
            scores[seed] = {}
            for arm in ARMS:
                result = evaluate(rows[seed, arm], configuration(seed, arm), samples, suffix=SUFFIX)
                scores[seed][arm] = result["bpb"][arm]
                if arm == FULL:
                    full_replay[seed] = result["bpb"]
        means = {arm: statistics.mean(r[arm] for r in scores.values()) for arm in ARMS}
        runs[length] = dict(bpb=scores, means=means, full_replay=full_replay,
                            interventions=replay_summary(full_replay))
        print(length, means, flush=True)
    if revision() != start:
        raise RuntimeError("source drift during history sweep")
    return dict(
        status="exploratory, frozen checkpoints, overlapping histories, disjoint suffixes",
        revision=start, environment=env, sources=sources(),
        analysis_sha256=_file_sha256(Path(__file__).with_name("analyze_lean_quality.py")),
        history_sha256=_file_sha256(Path(__file__)), input_sha256=_file_sha256(report_path),
        validation_sha256=digest, scoring_suffix=SUFFIX, targets=target.numel(),
        target_sha256=expected, original_scores_replayed=len(rows),
        stream_max_abs_logit_error=parity, results=runs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--report", type=Path,
                        default=ROOT / "artifacts" / "lean_e6_quality_sm75_2026-12-18.json")
    args = parser.parse_args()
    result = run(args.report)
    write_json(args.output, result)

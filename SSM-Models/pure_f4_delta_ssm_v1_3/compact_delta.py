"""Remove the unused second rank and rows from a working-only control."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import torch

from .benchmark_train import TrainingConfig, _build_model, _file_sha256
from .data import tiny_shakespeare_bytes
from .lean_quality import ROOT, SEEDS, batches, environment, revision, write_json
from .model import ExceptionalDeltaLM, parameter_count
from .protected_text import CONTROL

REPORT = ROOT / "artifacts/protected_text_sm75_2026-12-18.json"


def compact(model: ExceptionalDeltaLM) -> ExceptionalDeltaLM:
    """Build a fresh inference model. The source model and its cache remain valid."""
    cfg = model.config
    if not cfg.disable_bindings or not cfg.protected_slots:
        raise ValueError("only a trained working-only control can be reduced exactly")
    config = replace(
        cfg, update_rank=1, protected_slots=0, disable_bindings=False, local_delta=True,
        memory_width=cfg.memory_width - cfg.protected_slots,
        local_read_width=model.blocks[0].local_read[0].out_features,
    )
    reduced = ExceptionalDeltaLM(config).to(model.embedding.weight)
    reduced.load_state_dict({k: t for k, t in model.state_dict().items() if ".binding." not in k},
                            strict=True)
    return reduced.eval()


@torch.inference_mode()
def check(original, reduced, validation, valid):
    error, different, loss = 0.0, 0, 0.0
    for x, y in validation:
        expected = original(x.cuda())["logits"]
        actual = reduced(x.cuda())["logits"]
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
        error = max(error, float((actual - expected).abs().max()))
        different += int((actual.argmax(-1) != expected.argmax(-1)).sum())
        loss += float(torch.nn.functional.cross_entropy(actual.flatten(0, 1), y.cuda().flatten()))
    x = valid[:4128].cuda()[None]
    full = reduced(x)["logits"]
    before = original(x)["logits"]
    torch.testing.assert_close(full, before, atol=1e-4, rtol=1e-4)
    cache, parts = None, []
    for part in (x[:, :4096], *x[:, 4096:].split(1, dim=1)):
        result = reduced(part, cache)
        cache = result["states"]
        parts.append(result["logits"])
        size = sum(t.untyped_storage().nbytes() for s in cache for t in (s.memory, s.convolution))
        if size != 4 * reduced.cache_scalars:
            raise ValueError("unexpected retained storage")
    stream = torch.cat(parts, dim=1)
    torch.testing.assert_close(stream, full, atol=1e-4, rtol=1e-4)
    return dict(max_validation_abs_logit_error=error, changed_top_bytes=different,
                bits_per_byte=loss / len(validation) / math.log(2),
                max_long_abs_logit_error=float((full - before).abs().max()),
                max_stream_abs_logit_error=float((full - stream).abs().max()),
                cache_bytes=4 * reduced.cache_scalars, parameters=parameter_count(reduced))


def run(source: Path, output: Path):
    start = revision()
    env = environment()
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    valid, sha = tiny_shakespeare_bytes("validation", offline=True)
    if sha != report["validation_sha256"] or env != report["environment"]:
        raise ValueError("validation or runtime mismatch")
    output.mkdir(parents=True, exist_ok=False)
    results = {}
    for seed in SEEDS:
        cell, = [c for c in report["results"] if c["config"]["seed"] == seed]
        cfg = TrainingConfig(**cell["config"])
        row = cell["rows"][CONTROL]
        path = source / Path(row["checkpoint"]).name
        if _file_sha256(path) != row["checkpoint_sha256"]:
            raise ValueError("checkpoint mismatch")
        original = _build_model(CONTROL, cfg).cuda().eval()
        original.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["model"])
        reduced = compact(original)
        result = check(original, reduced, batches(cfg, valid), valid)
        if abs(result["bits_per_byte"] - row["final_bits_per_byte"]) > 1e-5:
            raise ValueError("replay drift")
        target = output / f"compact_{seed}.pt"
        reduced.save_checkpoint(target, dict(seed=seed, source_sha256=row["checkpoint_sha256"]))
        results[seed] = dict(**result, checkpoint_sha256=_file_sha256(target))
        print(seed, result, flush=True)
    if start != revision():
        raise RuntimeError("source drift")
    write_json(output / "compact.json", dict(
        revision=start, environment=env, results=results, validation_sha256=sha,
        source_report_sha256=_file_sha256(REPORT), runner_sha256=_file_sha256(Path(__file__)),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.source, args.output)

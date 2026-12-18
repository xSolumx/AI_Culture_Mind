"""Verify a saved checkpoint and exercise compact text or pointer recall on SM75."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .benchmark_train import TrainingConfig, _build_model, _file_sha256
from .lean_quality import ROOT
from .model import ExceptionalDeltaConfig, ExceptionalDeltaLM
from .protected_recall import evaluate


def load(path: Path):
    digest = _file_sha256(path)
    for family, report in (
        ("compact", "compact_delta_sm75_2026-12-18.json"),
        ("pointer", "pointer_delta_recall_sm75_2026-12-18.json"),
    ):
        rows = json.loads((ROOT / "artifacts" / report).read_text(encoding="utf-8"))["results"]
        if isinstance(rows, list):
            rows = {str(r["seed"]): r for r in rows}
        for seed, row in rows.items():
            if row["checkpoint_sha256"] != digest:
                continue
            data = torch.load(path, weights_only=True, map_location="cpu")
            if family == "compact":
                model = ExceptionalDeltaLM(ExceptionalDeltaConfig(**data["config"]))
                model.load_state_dict(data["state_dict"], strict=True)
            else:
                model = _build_model("pointer_delta", TrainingConfig(
                    d_model=64, layers=2, memory_width=8, update_rank=1,
                    channel_mixer="swiglu", readout_mode="vector",
                ))
                model.load_state_dict(data, strict=True)
            return family, int(seed), model.eval()
    raise ValueError("expected a published compact or pointer checkpoint digest")


@torch.inference_mode()
def demo(path: Path, prompt: str, count: int):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
        raise RuntimeError("this demo requires CUDA SM75")
    family, seed, model = load(path)
    model.cuda()
    if family == "pointer":
        print(json.dumps(evaluate(model, seed, 4096, copy_only=True), indent=2))
        return
    if not prompt or count < 1:
        raise ValueError("need a prompt and a positive number of bytes")
    x = torch.tensor([list(prompt.encode("utf-8"))], device="cuda")
    cache = None
    output = bytearray()
    torch.manual_seed(seed)
    for _ in range(count):
        result = model(x, cache)
        cache = result["states"]
        x = torch.multinomial((result["logits"][:, -1] / 0.8).softmax(-1), 1)
        output.append(int(x.item()))
    print(prompt + output.decode("utf-8", errors="replace"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--prompt", default="KING RICHARD:\n")
    parser.add_argument("--bytes", type=int, default=160)
    args = parser.parse_args()
    demo(args.checkpoint, args.prompt, args.bytes)

"""Fresh validation generations, with and without the learned turn policy."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from pure_f4_delta_ssm_v1_3.data import tiny_shakespeare_bytes
from pure_f4_delta_ssm_v1_3.lean_quality import write_json

from ..train import SEEDS
from .generation import diagnostics
from .sample import generate, load_models
from .score import contrasts
from .turns import director


def run(root, folder):
    data, sha = tiny_shakespeare_bytes("validation", offline=True)
    text = bytes(data.tolist())
    cases = contrasts(text)
    offsets = [cases[i][0] for i in np.linspace(0, len(cases) - 1, 8, dtype=int)]
    rows = []
    for seed in SEEDS:
        models = load_models(root, folder, seed)
        for i, end in enumerate(offsets):
            prefix = text[end - 512 : end]
            rng = 700 + 17 * i
            row = {
                "end": end,
                "seed": seed,
                "prompt": prefix.decode(),
                "sample_seed": rng,
                "results": {},
            }
            for mode in ("exact", "error"):
                for guided in (True, False) if i % 2 else (False, True):
                    guide = director(folder, prefix, rng) if guided else None
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    generated = generate(models, prefix, 384, mode, 0.85, rng, guide)
                    torch.cuda.synchronize()
                    duration = time.perf_counter() - start
                    record = {
                        "text": generated.decode(errors="replace"),
                        "seconds": duration,
                        **diagnostics(prefix, generated),
                    }
                    if guide is not None:
                        record.update(
                            forced=guide.forced,
                            boundaries=guide.boundaries,
                            guard_positions=guide.blocked,
                        )
                    row["results"][mode + ("_guided" if guided else "")] = record
            rows.append(row)
            print(seed, end, flush=True)
    write_json(
        folder / "directed.json",
        {"rows": rows, "temperature": 0.85, "validation_sha256": sha},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    run(a.root, a.folder)

"""Matched continuations from actual test passages, plus descriptive diagnostics."""

import argparse
import re
from pathlib import Path

import numpy as np
from pure_f4_delta_ssm_v1_3.data import tiny_shakespeare_bytes
from pure_f4_delta_ssm_v1_3.lean_quality import write_json

from ..train import SEEDS
from .sample import MODES, generate, load_models
from .score import contrasts, turns


def diagnostics(prompt, reply):
    cast = {name for _, _, name in turns(prompt)}
    emitted = [name for i, _, name in turns(prompt + reply) if i >= len(prompt)]
    words = re.findall(rb"[a-z]+(?:'[a-z]+)?", reply.lower())
    grams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
    lines = [
        line.strip()
        for line in reply.splitlines()
        if line.strip() and not line.endswith(b":")
    ]
    return {
        "headers": len(emitted),
        "outside": sum(n not in cast for n in emitted),
        "fourgrams": len(grams),
        "repeated_fourgrams": len(grams) - len(set(grams)),
        "lines": len(lines),
        "repeated_lines": len(lines) - len(set(lines)),
    }


def run(root, folder):
    data, sha = tiny_shakespeare_bytes("test", offline=True)
    text = bytes(data.tolist())
    cases = contrasts(text)
    offsets = [cases[i][0] for i in np.linspace(0, len(cases) - 1, 8, dtype=int)]
    records = []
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
            for mode in MODES:
                generated = generate(models, prefix, 384, mode, 0.85, rng)
                row["results"][mode] = {
                    "text": generated.decode(errors="replace"),
                    **diagnostics(prefix, generated),
                }
            records.append(row)
            print(
                seed, end, [r["headers"] for r in row["results"].values()], flush=True
            )
    write_json(
        folder / "generation.json",
        {"rows": records, "temperature": 0.85, "test_sha256": sha},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    run(a.root, a.folder)

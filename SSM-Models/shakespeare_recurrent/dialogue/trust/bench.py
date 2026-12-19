"""Measure the selected gate with the old CUDA graph and the original prompts."""

import json

from pure_f4_delta_ssm_v1_3.data import tiny_shakespeare_bytes
from pure_f4_delta_ssm_v1_3.lean_quality import environment, write_json

from ...train import SEEDS
from ..generation import diagnostics
from ..sample import generate, load_models
from ..timing import measure
from .study import HERE, fingerprint, load, paths


def run(root, folder, out):
    env = environment()
    valid, sha = tiny_shakespeare_bytes("validation", offline=True)
    samples = json.loads((HERE.parent / "artifacts/generation.json").read_text())
    times = []
    records = []
    for i, seed in enumerate(SEEDS):
        selected, w = load(out, folder, seed)
        models = load_models(root, folder, seed)
        modes = ["error", "temperature", selected]
        for n in (512, 4032):
            for k in modes[i:] + modes[:i]:
                r = measure(models, "error", valid, n, gate=w.get(k))
                print(
                    seed,
                    n,
                    k,
                    r["max_diff"],
                    r["changes"],
                    r["ms"]["greedy"],
                    flush=True,
                )
                times.append({"seed": seed, "prefix": n, "mode": k, **r})
        for example in samples["rows"]:
            if example["seed"] != seed:
                continue
            prefix = example["prompt"].encode()
            record = {k: example[k] for k in ("seed", "sample_seed", "end")}
            record["results"] = {}
            for k in modes:
                text = generate(
                    models,
                    prefix,
                    384,
                    "error",
                    samples["temperature"],
                    example["sample_seed"],
                    gate=w.get(k),
                )
                record["results"][k] = {
                    "text": text.decode(errors="replace"),
                    **diagnostics(prefix, text),
                }
            records.append(record)
    write_json(
        out / "bench.json",
        {
            "environment": env,
            "validation_sha256": sha,
            "fit_sha256": fingerprint(out),
            "timing": times,
            "generation": records,
            "temperature": samples["temperature"],
        },
    )


if __name__ == "__main__":
    a = paths().parse_args()
    run(a.root, a.folder, a.out)

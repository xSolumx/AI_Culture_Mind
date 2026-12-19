"""Exploratory paired generations from six prompts per outside play, no refitting."""

import json

import numpy as np
from pure_f4_delta_ssm_v1_3.lean_quality import environment, write_json

from ...train import SEEDS
from ..generation import diagnostics
from ..sample import generate, load_models
from ..turns import director
from .plays import DIGESTS, parse, source
from .study import HERE, fingerprint, load, paths


def run(root, folder, out):
    env = environment()
    evaluation = json.loads((out / "evaluation.json").read_text())
    if evaluation["fit_sha256"] != fingerprint(out):
        raise ValueError("different gate")
    if json.loads((folder / "turns.json").read_text()) != json.loads(
        (HERE.parent / "artifacts/turns.json").read_text()
    ):
        raise ValueError("different turn policy")
    rows = []
    for seed in SEEDS:
        choice, w = load(out, folder, seed)
        models = load_models(root, folder, seed)
        for play, name in enumerate(DIGESTS):
            body, _, _ = parse(source(out / "source", name))
            pairs = evaluation["studies"][name]["cases"]["matched"]
            for i, j in enumerate(np.linspace(0, len(pairs) - 1, 6, dtype=int)):
                pos = pairs[j][0]
                prefix = body[pos - 512 : pos]
                rng = 2300 + play * 100 + i
                results = {}
                for arm in ("error", "temperature", choice):
                    for guided in (False, True):
                        guide = director(folder, prefix, rng) if guided else None
                        text = generate(
                            models,
                            prefix,
                            384,
                            "error",
                            0.85,
                            rng,
                            guide,
                            gate=w.get(arm),
                        )
                        entry = {
                            "text": text.decode(errors="replace"),
                            **diagnostics(prefix, text),
                        }
                        if guided:
                            entry.update(
                                forced=guide.forced,
                                boundaries=guide.boundaries,
                                guard_positions=guide.blocked,
                            )
                        results[arm + ("_guided" if guided else "")] = entry
                rows.append(
                    {
                        "play": name,
                        "end": pos,
                        "sample_seed": rng,
                        "seed": seed,
                        "results": results,
                    }
                )
            print(seed, name, flush=True)
    write_json(
        out / "scenes.json",
        {
            "environment": env,
            "fit_sha256": fingerprint(out),
            "temperature": 0.85,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    a = paths().parse_args()
    run(a.root, a.folder, a.out)

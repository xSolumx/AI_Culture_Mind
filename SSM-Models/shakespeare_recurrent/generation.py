"""Sample all seeds with fixed prompts. Measure longest exact training overlap."""

import argparse
from pathlib import Path

from pure_f4_delta_ssm_v1_3.data import tiny_shakespeare_bytes
from pure_f4_delta_ssm_v1_3.lean_quality import write_json
from pure_f4_delta_ssm_v1_3.trefoil_demo import generate as duet_generate

from .evaluate import policy_for, student
from .sample import generate
from .train import SEEDS


def longest(data, text):
    """Extend the current best only when an exact longer prefix is in the corpus."""
    best = b""
    for i in range(len(text)):
        n = len(best) + 1
        while i + n <= len(text) and text[i : i + n] in data:
            best = text[i : i + n]
            n += 1
    return best


def audit(base, output):
    train, sha = tiny_shakespeare_bytes("train", offline=True)
    corpus = bytes(train.tolist())
    records = []
    for arm in ("duet", "light", "extended"):
        for seed in SEEDS:
            m, r = student(base, output, arm, seed)
            if r["train_sha256"] != sha:
                raise ValueError("different train split")
            for copy in (False, True):
                policy = policy_for(base, output, arm, seed) if copy else None
                sample = duet_generate if arm == "duet" else generate
                for prompt, rng in (
                    ("ROMEO:\n", 41),
                    ("KING RICHARD III:\n", 61),
                    ("To be, or not to be", 89),
                ):
                    text = sample(m, prompt, 512, 0.85, rng, policy)[len(prompt) :]
                    raw = text.encode("utf-8")
                    if len(raw) != 512 or "\ufffd" in text:
                        raise ValueError("non-UTF8 sample")
                    match = longest(corpus, raw)
                    records.append(
                        {
                            "arm": arm,
                            "seed": seed,
                            "copy": copy,
                            "sample_seed": rng,
                            "checkpoint_sha256": r["checkpoint_sha256"],
                            "prompt": prompt,
                            "continuation": text,
                            "longest_bytes": len(match),
                            "overlap": match.decode(),
                        }
                    )
                print(
                    arm,
                    seed,
                    copy,
                    [r["longest_bytes"] for r in records[-3:]],
                    flush=True,
                )
    write_json(
        output / "samples.json",
        {"train_sha256": sha, "temperature": 0.85, "rows": records},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    audit(a.base, a.output)

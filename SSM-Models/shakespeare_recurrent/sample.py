"""Generate from a verified local Shakespeare checkpoint."""

import argparse
import base64
import math
from pathlib import Path

import torch
from pure_f4_delta_ssm_v1_3.dynamic_keys import discover

from .decode import Stream
from .evaluate import policy_for
from .train import SEEDS, load


@torch.inference_mode()
def generate(model, prompt, length, temperature=0.85, sample_seed=41, policy=None):
    if not prompt or length < 0 or temperature < 0 or not math.isfinite(temperature):
        raise ValueError(
            "nonempty prompt, nonnegative length and finite nonnegative temperature required"
        )
    ids = torch.tensor([list(prompt.encode())], device="cuda", dtype=torch.long)
    rng = torch.Generator(device="cuda").manual_seed(sample_seed)
    stream = None
    generated = []
    for _ in range(length):
        if stream is not None:
            scores = stream.step(generated[-1])
        elif ids.size(1) >= 128:
            stream = Stream(model, ids, policy=policy)
            scores = stream.initial
        else:
            scores = model(ids)["logits"]
            if policy is not None:
                scores = policy(scores, discover(ids, alternatives=True)[0])
            scores = scores[:, -1:]
        if temperature == 0:
            token = scores.argmax(-1)
        else:
            p = (scores[:, 0] / temperature).softmax(-1)
            token = (p / torch.empty_like(p).exponential_(generator=rng)).argmax(
                -1, keepdim=True
            )
        generated.append(token)
        if stream is None:
            ids = torch.cat((ids, token), dim=1)
    suffix = torch.cat(generated, 1)[0].tolist() if generated else []
    return prompt + bytes(suffix).decode(errors="replace")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "folder", type=Path, help="directory with hybrid_SEED.pt and its JSON report"
    )
    p.add_argument("--prompt", default="ROMEO:\n")
    p.add_argument("--prompt-base64", help=argparse.SUPPRESS)
    p.add_argument("--length", type=int, default=384)
    p.add_argument(
        "--temperature", type=float, default=0.85, help="zero selects greedy decoding"
    )
    p.add_argument("--seed", type=int, choices=SEEDS, default=3109)
    p.add_argument("--sample-seed", type=int, default=41)
    p.add_argument("--copy", action="store_true")
    a = p.parse_args()
    text = (
        base64.b64decode(a.prompt_base64, validate=True).decode()
        if a.prompt_base64
        else a.prompt
    )
    m, _ = load(a.folder, a.seed)
    policy = policy_for(None, a.folder, ".", a.seed) if a.copy else None
    print(generate(m, text, a.length, a.temperature, a.sample_seed, policy))

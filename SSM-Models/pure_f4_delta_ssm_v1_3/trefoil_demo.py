"""Sample a trained Shakespeare model in WSL on SM75, including short prompts."""

import argparse
import base64
from pathlib import Path

import torch

from .trefoil_decode import Decoder
from .trefoil_train import ARMS, restore


@torch.inference_mode()
def generate(model, prompt, length, temperature, seed, policy=None):
    if not prompt or length < 0 or temperature <= 0:
        raise ValueError("use a nonempty prompt, a nonnegative length and positive temperature")
    ids = torch.tensor([list(prompt.encode("utf-8"))], device="cuda")
    rng = torch.Generator(device="cuda").manual_seed(seed)
    decoder = None
    result = []
    for _ in range(length):
        if decoder is not None:
            logits = decoder.step(result[-1])
        elif ids.shape[1] >= model.cfg.window:
            decoder = Decoder(model, ids, fused=True, policy=policy)
            logits = decoder.initial
        else:
            logits = model(ids)["logits"]
            if policy is not None:
                from .dynamic_keys import discover
                logits = policy(logits, discover(ids, alternatives=True)[0])
            logits = logits[:, -1:]
        # Exponential race samples directly on-device without a host round trip.
        probs = (logits[:, 0] / temperature).softmax(-1)
        token = (probs / torch.empty_like(probs).exponential_(generator=rng)).argmax(-1, keepdim=True)
        result.append(token)
        if decoder is None:
            ids = torch.cat((ids, token), dim=1)
    suffix = torch.cat(result, dim=1)[0].tolist() if result else []
    return prompt + bytes(suffix).decode("utf-8", errors="replace")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("--arm", default="student", choices=[a for a in ARMS if a != "mamba3"])
    parser.add_argument("--seed", type=int, default=3109)
    parser.add_argument("--sample-seed", type=int, default=41)
    parser.add_argument("--prompt", default="ROMEO:\n")
    parser.add_argument("--prompt-base64", help=argparse.SUPPRESS)
    parser.add_argument("--length", type=int, default=384)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--copy", action="store_true", help="enable the optional Shakespeare suffix selector")
    args = parser.parse_args()
    if args.prompt_base64 is not None:
        args.prompt = base64.b64decode(args.prompt_base64, validate=True).decode("utf-8")
    model = restore(args.cohort, args.arm, args.seed)
    policy = None
    if args.copy:
        if args.arm != "student" or args.cohort.name != "cohort":
            parser.error("--copy requires the primary student in cohort")
        from .trefoil_keys import load_policy
        policy = load_policy(args.cohort.parent, args.arm, args.seed)
    print(generate(model, args.prompt, args.length, args.temperature, args.sample_seed, policy))

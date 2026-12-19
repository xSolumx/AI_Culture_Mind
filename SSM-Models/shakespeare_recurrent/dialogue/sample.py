"""Generate Shakespeare with verified exact, learned or error-corrected memory."""

import argparse
import base64
import math
from pathlib import Path

import torch
from pure_f4_delta_ssm_v1_3.benchmark_train import _file_sha256

from ..decode import Stream
from ..train import SEEDS
from .memory import encode
from .stream import Retrieval
from .train import load_key, model_pair

MODES = ("exact", "learned", "error")


def load_models(root, folder, seed):
    m, p, meta = model_pair(root, seed)
    key, a = load_key(folder, seed)
    error, b = load_key(folder, seed, "error")
    if (
        meta["checkpoint_sha256"] != a["base_sha256"]
        or a["policy_sha256"] != _file_sha256(root / "extended" / f"policy_{seed}.pt")
        or a["schedule_sha256"] != b["schedule_sha256"]
    ):
        raise ValueError("wrong language model, suffix selector or key readout")
    return m, p, key, error


def decoder(models, prefix, mode, *, gate=None):
    model, policy, key, error = models
    if mode not in MODES:
        raise ValueError(mode)
    if gate is not None:
        from .trust.stream import TrustRetrieval

        if mode != "error":
            raise ValueError("trust gate requires error memory")
        retrieval = TrustRetrieval(key, error, gate)
    else:
        retrieval = (
            None
            if mode == "exact"
            else Retrieval(key, error if mode == "error" else None)
        )
    return Stream(model, prefix, policy, retrieval=retrieval)


@torch.inference_mode()
def generate(
    models,
    prompt,
    length,
    mode,
    temperature=0.85,
    sample_seed=41,
    director=None,
    *,
    gate=None,
):
    if (
        not prompt
        or not 0 <= length <= 65536
        or not math.isfinite(temperature)
        or temperature < 0
        or mode not in MODES
        or (gate is not None and mode != "error")
    ):
        raise ValueError("invalid prompt, length, temperature or mode")
    ids = torch.tensor([list(prompt)], device="cuda", dtype=torch.long)
    rng = torch.Generator(device="cuda").manual_seed(sample_seed)
    stream = None
    result = []
    model, policy, key, error = models
    for _ in range(length):
        if stream is not None:
            z = stream.step(result[-1])
        elif ids.shape[1] >= 128:
            if ids.shape[1] > 4096:
                # Stream the rest instead of allocating quadratic attention masks.
                stream = decoder(models, ids[:, :4096], mode, gate=gate)
                for t in ids[:, 4096:].split(1, 1):
                    z = stream.step(t)
            else:
                stream = decoder(models, ids, mode, gate=gate)
                z = stream.initial
        else:
            h, bare, z, _ = encode(model, ids, policy)
            if mode != "exact":
                z = key.read(h, ids, bare, z)
                if mode == "error":
                    pointer = z
                    z = error.read(h, ids, pointer)
                    if gate is not None:
                        from .trust.gate import predict

                        z = predict(bare, pointer, z, gate)
            z = z[:, -1:]
        forced = None if director is None else director.select(z)
        if director is not None and forced is None:
            z = director.guard(z)
        if temperature == 0:
            token = z.argmax(-1)
        else:
            prob = (z[:, 0] / temperature).softmax(-1)
            token = (prob / torch.empty_like(prob).exponential_(generator=rng)).argmax(
                -1, keepdim=True
            )
        if director is not None:
            if forced is not None:
                token = forced
            director.append(int(token.item()), forced is not None)
        result.append(token)
        if stream is None:
            ids = torch.cat((ids, token), 1)
    return bytes(torch.cat(result, 1)[0].tolist()) if result else b""


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--mode", choices=(*MODES, "trust"), default="error")
    p.add_argument(
        "--dialogue",
        action="store_true",
        help="enable learned speaker selection and the trigram guard",
    )
    p.add_argument("--prompt", default="JULIET:\n")
    p.add_argument("--prompt-base64", help=argparse.SUPPRESS)
    p.add_argument("--seed", type=int, choices=SEEDS, default=3109)
    p.add_argument("--length", type=int, default=384)
    p.add_argument("--temperature", type=float, default=0.85)
    p.add_argument("--sample-seed", type=int, default=41)
    a = p.parse_args()
    prompt = (
        base64.b64decode(a.prompt_base64, validate=True)
        if a.prompt_base64
        else a.prompt.encode()
    )
    models = load_models(a.root, a.folder, a.seed)
    gate = None
    if a.mode == "trust":
        from .trust.study import HERE, load

        selected, weights = load(HERE / "artifacts", a.folder, a.seed)
        gate = weights[selected]
        a.mode = "error"
    guide = None
    if a.dialogue:
        from .turns import director

        guide = director(a.folder, prompt, a.sample_seed)
    print(
        (
            prompt
            + generate(
                models,
                prompt,
                a.length,
                a.mode,
                a.temperature,
                a.sample_seed,
                guide,
                gate=gate,
            )
        ).decode(errors="replace")
    )

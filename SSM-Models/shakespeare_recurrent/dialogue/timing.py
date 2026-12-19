"""Paired SM75 decoder check. Compare prefixes before and across an index wrap."""

import argparse
import math
from pathlib import Path
from statistics import median

import torch
from pure_f4_delta_ssm_v1_3.data import tiny_shakespeare_bytes
from pure_f4_delta_ssm_v1_3.lean_quality import environment, write_json
from pure_f4_delta_ssm_v1_3.trefoil_benchmark import elapsed, size
from torch.nn import functional as F

from ..train import SEEDS
from .memory import encode
from .sample import MODES, decoder, load_models


@torch.inference_mode()
def measure(models, mode, data, n, *, gate=None):
    model, policy, key, error = models
    tokens = data[: n + 129][None].cuda()
    inputs = tokens[:, :-1]
    h, bare, exact, _ = encode(model, inputs, policy)
    p = exact if mode == "exact" else key.read(h, inputs, bare, exact)
    z = error.read(h, inputs, p, start=n - 1) if mode == "error" else p[:, n - 1 :]
    if gate is not None:
        from .trust.gate import predict

        z = predict(bare[:, n - 1 :], p[:, n - 1 :], z, gate)
    prefix = inputs[:, :n]
    steps = inputs[:, n:].split(1, 1)
    stream = decoder(models, prefix, mode, gate=gate)
    state = [t.clone() for t in stream.tensors]

    def reset():
        for t, s in zip(stream.tensors, state, strict=True):
            t.copy_(s)

    def replay():
        for t in steps:
            stream.step(t)

    def greedy():
        s = stream.initial
        for _ in steps:
            s = stream.step(s.argmax(-1))

    def prefill():
        a, b, e, _ = encode(model, prefix, policy)
        if mode != "exact":
            v = key.read(a, prefix, b, e)
            if mode == "error":
                corrected = error.read(a, prefix, v)
                if gate is not None:
                    predict(b[:, -1:], v[:, -1:], corrected[:, -1:], gate)

    actual = torch.cat([stream.initial] + [stream.step(t).clone() for t in steps], 1)
    torch.testing.assert_close(actual, z, atol=0.001, rtol=0.0003)
    drift = [
        float(F.nll_loss(lp[0], tokens[0, n:])) / math.log(2) for lp in (actual, z)
    ]
    top = int((actual.argmax(-1) != z.argmax(-1)).sum())
    samples = {"fixed": [], "greedy": [], "prefill_forward": []}
    for _ in range(2):
        reset()
        greedy()
        prefill()
    for _ in range(9):
        reset()
        samples["fixed"].append(elapsed(replay, 1) / 128)
        reset()
        samples["greedy"].append(elapsed(greedy, 1) / 128)
        samples["prefill_forward"].append(elapsed(prefill, 1))
    return {
        "max_diff": float((actual - z).abs().max()),
        "changes": top,
        "trace_bpb": drift,
        "state_bytes": size(stream.tensors),
        "samples": samples,
        "ms": {k: median(v) for k, v in samples.items()},
    }


def run(root, folder):
    data, sha = tiny_shakespeare_bytes("validation", offline=True)
    rows = []
    for i, seed in enumerate(SEEDS):
        models = load_models(root, folder, seed)
        for n in (512, 4032):
            for mode in MODES[i:] + MODES[:i]:
                r = measure(models, mode, data, n)
                rows.append({"seed": seed, "prefix": n, "mode": mode, **r})
                print(seed, n, mode, r["max_diff"], r["changes"], r["ms"], flush=True)
    write_json(
        folder / "timing.json",
        {"validation_sha256": sha, "environment": environment(), "rows": rows},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    run(a.root, a.folder)

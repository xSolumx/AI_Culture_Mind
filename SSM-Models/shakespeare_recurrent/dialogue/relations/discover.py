"""Compile a shared cyclic action from observed network decisions alone."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from pure_f4_delta_ssm_v1_3.benchmark_train import _file_sha256
from pure_f4_delta_ssm_v1_3.data import tiny_shakespeare_bytes
from pure_f4_delta_ssm_v1_3.lean_quality import environment, write_json
from torch import nn

from .policy import SEEDS, Policy, R, lexicon
from .shared import Shared
from .stress import acyclic, assess, paired


def complete(edges):
    """edges contains (form, opaque source, opaque destination) from the model."""
    forms = sorted({k for k, _, _ in edges})
    if len(forms) != 3:
        raise ValueError("missing form")
    fits = []
    for tail in itertools.permutations(range(1, R)):
        order = (0, *tail)
        if order[1] > order[-1]:
            continue
        offsets = {
            k: {(order[t] - order[s]) % R for f, s, t in edges if f == k} for k in forms
        }
        if all(len(v) == 1 for v in offsets.values()):
            shifts = [next(iter(offsets[k])) for k in forms]
            fits.append((order, shifts))
    if len(fits) != 1:
        raise ValueError(f"expected one consistent order, found {len(fits)}")
    order, shifts = fits[0]
    return (
        np.array([[order.index((order[i] + d) % R) for i in range(R)] for d in shifts]),
        order,
        shifts,
    )


class Completed(nn.Module):
    def __init__(self, reader, patterns, lookup):
        super().__init__()
        self.reader = reader
        self.register_buffer("patterns", patterns)
        self.register_buffer(
            "permutation", torch.eye(R, device=patterns.device)[lookup]
        )

    def forward(self, tokens):
        retained = self.reader(tokens)[..., : 5 + R]
        key = retained[..., 4 : 4 + R].softmax(-1)
        forms = (tokens[..., [0, 2]].unsqueeze(-2) == self.patterns).all(-1)
        if not forms.any(-1).all():
            raise ValueError("unknown wording")
        # form maps source to destination. Transport the soft key, leaving the write unchanged.
        matrix = self.permutation[forms.long().argmax(-1)]
        action = (key.unsqueeze(-2) @ matrix).squeeze(-2)
        return torch.cat([retained, action.clamp_min(1e-20).log()], -1)


@torch.no_grad()
def compile_reader(reader, observed, permutation):
    features = reader(observed[None])[0]
    src = features[:, 4 : 4 + R].argmax(1).tolist()
    dst = features[:, -R:].argmax(1).tolist()
    patterns, indices = torch.unique(observed[:, [0, 2]], dim=0, return_inverse=True)
    transitions = [
        (f, int(permutation[s]), int(permutation[t]))
        for f, s, t in zip(indices.tolist(), src, dst, strict=True)
    ]
    table, order, shifts = complete(transitions)
    true_ids = np.argsort(permutation)[table[:, permutation]]
    details = {
        "relabel": permutation.tolist(),
        "patterns": patterns.tolist(),
        "edges": transitions,
        "coordinates": list(order),
        "shifts": shifts,
        "table": true_ids.tolist(),
    }
    return Completed(
        reader, patterns, torch.as_tensor(true_ids, device=observed.device)
    ), details


def run(folder):
    env = environment()
    text, sha = tiny_shakespeare_bytes("train", offline=True)
    book = lexicon(bytes(text.tolist()))
    observed = torch.as_tensor(
        book[np.arange(3)[None, :] != (np.arange(R) % 2)[:, None]], device="cuda"
    )
    results = {}
    for seed in SEEDS:
        key = f"dense_{seed}"
        path = folder / (key + ".pt")
        ref = json.loads((folder / (key + ".json")).read_text())
        if _file_sha256(path) != ref["sha256"] or ref["train_sha256"] != sha:
            raise ValueError(key)
        model = Policy()
        model.bind = Shared("dense")
        model.cuda().eval()
        model.load_state_dict(torch.load(path, map_location="cuda", weights_only=True))
        model.bind, record = compile_reader(
            model.bind, observed, np.random.default_rng(seed).permutation(R)
        )
        rng = np.random.default_rng(15151)
        long = acyclic(rng, 512, 24)
        seen, held = paired(rng, 1024)
        record["cases"] = {
            "observed": assess(model, seen, book, 3),
            "excluded": assess(model, held, book, 3),
            "acyclic": assess(model, long, book, 24),
        }
        results[key] = record
        print(
            key,
            record["coordinates"],
            record["shifts"],
            [x["endpoint"] for x in record["cases"].values()],
        )
    write_json(folder / "discovery.json", {"environment": env, "cases": results})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    run(p.parse_args().folder)

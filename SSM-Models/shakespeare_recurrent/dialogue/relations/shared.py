"""Compare supplied symmetry, the wrong symmetry, and an unrestricted stochastic action."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from pure_f4_delta_ssm_v1_3.benchmark_train import _file_sha256
from pure_f4_delta_ssm_v1_3.data import tiny_shakespeare_bytes
from pure_f4_delta_ssm_v1_3.lean_quality import environment, write_json
from torch import nn

from .policy import SEEDS, VOCAB, Policy, R, lexicon, run
from .stress import acyclic, assess, paired

OPS = ("cyclic", "dense", "wrong")


class Shared(nn.Module):
    def __init__(self, op):
        super().__init__()
        self.op = op
        self.embed = nn.Embedding(len(VOCAB), 16)
        self.key = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, R))
        self.phrase = nn.Sequential(nn.Linear(32, 32), nn.SiLU())
        self.binding = nn.Linear(32, 5)
        self.action = nn.Linear(32, R * R if op == "dense" else R)
        order = torch.tensor([0, 2, 1, 4, 5, 3]) if op == "wrong" else torch.arange(R)
        self.register_buffer("offset", (order[None, :] - order[:, None]) % R)

    def forward(self, tokens):
        left, verb, right = self.embed(tokens).unbind(2)
        ctx = self.phrase(torch.cat([left, right], -1))
        roles, gate = self.binding(ctx).split([4, 1], -1)
        key = self.key(verb)
        action = self.action(ctx)
        if self.op == "dense":
            matrix = action.unflatten(-1, (R, R)).softmax(-1)
        else:
            matrix = action.softmax(-1)[..., self.offset]
        dest = (key.softmax(-1).unsqueeze(-2) @ matrix).squeeze(-2)
        return torch.cat([roles, key, gate, dest.clamp_min(1e-20).log()], -1)


def experiment(folder):
    env = environment()
    text, sha = tiny_shakespeare_bytes("train", offline=True)
    book = lexicon(bytes(text.tolist()))
    rng = np.random.default_rng(15151)
    long = acyclic(rng, 512, 24)
    seen, held = paired(rng, 1024)
    report = {}
    for op in OPS:
        run(folder, True, op)
        for seed in SEEDS:
            name = f"{op}_{seed}"
            path = folder / (name + ".pt")
            meta = json.loads((folder / (name + ".json")).read_text())
            if meta["sha256"] != _file_sha256(path) or meta["train_sha256"] != sha:
                raise ValueError(name)
            model = Policy()
            model.bind = Shared(op)
            model.cuda().eval()
            model.load_state_dict(
                torch.load(path, map_location="cuda", weights_only=True)
            )
            cases = {
                "observed": assess(model, seen, book, 3),
                "excluded": assess(model, held, book, 3),
                "acyclic": assess(model, long, book, 24),
            }
            report[name] = cases
            print(name, *(c["endpoint"] for c in cases.values()), flush=True)
    write_json(folder / "shared.json", {"environment": env, "cases": report})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    experiment(p.parse_args().folder)

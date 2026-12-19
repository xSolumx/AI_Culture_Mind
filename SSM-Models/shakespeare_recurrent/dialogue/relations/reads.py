"""Matched ordinary name-aware single read and additional three-read interventions."""

import argparse
import json
from pathlib import Path

import torch
from pure_f4_delta_ssm_v1_3.benchmark_train import _file_sha256
from pure_f4_delta_ssm_v1_3.lean_quality import environment, write_json

from .exchange import Exchange
from .fit import SEEDS, score, train
from .replicate import other_plays
from .speech import load


def run(folder, first, plan, trust, anchor=False):
    env = environment()
    train(folder, first, names_one=not anchor, anchor=anchor)
    _, dev, vocab, sha = load(first, "cuda")
    other = other_plays(plan, trust, vocab, "cuda")
    for seed in SEEDS:
        for name, hops in (
            (("anchor", 3),) if anchor else (("names_one", 1), ("names_three", 3))
        ):
            key = f"{name}_{seed}"
            path = folder / (key + ".pt")
            meta = json.loads((folder / (key + ".json")).read_text())
            if meta["train_sha256"] != sha or meta["sha256"] != _file_sha256(path):
                raise ValueError(key)
            model = Exchange(len(vocab) + 2, hops, False, True, anchored=anchor).cuda()
            model.load_state_dict(
                torch.load(path, map_location="cuda", weights_only=True)
            )
            if hops == 1 or anchor:
                labels = ("reset_content",) if anchor else ()
                if score(model, dev, labels) != meta["scores"]:
                    raise ValueError("replay " + key)
                report = score(model, other, labels)
                write_json(
                    folder / ("more_" + key + ".json"),
                    {"scores": report, "sha256": meta["sha256"], "environment": env},
                )
            else:
                measures = score(
                    model, dev | other, ("reset", "reset_content", "reset_person")
                )
                write_json(
                    folder / ("reads_" + key + ".json"),
                    {"scores": measures, "sha256": meta["sha256"], "environment": env},
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--anchor", action="store_true")
    for part in ("folder", "first", "plan", "trust"):
        p.add_argument(part, type=Path)
    run(**vars(p.parse_args()))

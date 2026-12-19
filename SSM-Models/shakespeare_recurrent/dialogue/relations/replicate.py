"""Apply checkpoints to six other Shakespeare plays without refitting."""

import argparse
import json
from pathlib import Path

import torch
from pure_f4_delta_ssm_v1_3.benchmark_train import _file_sha256
from pure_f4_delta_ssm_v1_3.data import tiny_shakespeare_bytes
from pure_f4_delta_ssm_v1_3.lean_quality import environment, write_json

from ..plan.corpus import SOURCES, play
from ..trust.plays import DIGESTS, parse, shingles, source
from .exchange import Exchange, third_parties
from .fit import ARMS, EXTRA, SEEDS, interventions, score
from .speech import NEW, dataset, load, split_scenes


def other_plays(plan, trust, vocab, device):
    known = set(
        shingles(
            b"".join(
                bytes(tiny_shakespeare_bytes(split, offline=True)[0].tolist())
                for split in ("train", "validation", "test")
            )
        )
    )
    groups = {}
    for name in (*SOURCES, *DIGESTS):
        if name in SOURCES:
            body, _, meta = play(plan, name)
            raw = (plan / (name + ".html")).read_bytes()
            if name == "asyoulikeit":
                raw = raw.replace(b"<A NAME=2.5.1>SONG.</A><br>", b"")
        else:
            raw = source(trust, name)
            body, _, meta = parse(raw)
        blocks, _ = split_scenes(raw, body, meta["scenes"])
        if known.intersection(shingles(body)):
            raise ValueError("shared 12-gram " + name)
        groups[name] = dataset(blocks, vocab, device)
    return groups


def access(batch):
    slots = torch.arange(NEW + 1, device=batch.speakers.device)
    seen = (batch.speakers[..., None] == slots).float()
    routed = third_parties(seen, batch.hits).sum((1, 2)) > 0
    last = batch.hits[:, -1].clone()
    last.scatter_(1, batch.speakers[:, -1:], 0)
    named = last.sum(1) > 0
    match = last.gather(1, batch.answer[:, None]).squeeze(1) > 0
    return {
        "n": len(last),
        "can_route": int(routed.sum()),
        "last_named": int(named.sum()),
        "named_next": int(match.sum()),
        "hard_named": int((named & batch.hard()).sum()),
        "hard_match": int((match & batch.hard()).sum()),
    }


def run(folder, first, plan, trust):
    env = environment()
    _, dev, vocab, sha = load(first, "cuda")
    if {k.decode(): v for k, v in vocab.items()} != json.loads(
        (folder / "vocab.json").read_text()
    ):
        raise ValueError("training vocabulary")
    other = other_plays(plan, trust, vocab, "cuda")
    coverage = {k: access(b) for k, (b, _) in (dev | other).items()}
    write_json(folder / "coverage.json", coverage)
    for name, config in (ARMS | EXTRA).items():
        for seed in SEEDS:
            key = f"{name}_{seed}"
            meta = json.loads((folder / (key + ".json")).read_text())
            path = folder / (key + ".pt")
            if meta["train_sha256"] != sha or meta["sha256"] != _file_sha256(path):
                raise ValueError(key)
            model = Exchange(len(vocab) + 2, *config).cuda()
            model.load_state_dict(
                torch.load(path, map_location="cuda", weights_only=True)
            )
            # Require exact replay of the saved scene aggregates after loading.
            if score(model, dev, interventions(name)) != meta["scores"]:
                raise ValueError("replay " + key)
            report = score(model, other, interventions(name))
            write_json(
                folder / ("more_" + key + ".json"),
                {"scores": report, "sha256": meta["sha256"], "environment": env},
            )
        print(name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for part in ("folder", "first", "plan", "trust"):
        p.add_argument(part, type=Path)
    run(**vars(p.parse_args()))

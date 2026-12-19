"""Disentangle path extrapolation from composition of unseen instructions."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from pure_f4_delta_ssm_v1_3.benchmark_train import _file_sha256
from pure_f4_delta_ssm_v1_3.data import tiny_shakespeare_bytes
from pure_f4_delta_ssm_v1_3.lean_quality import environment, write_json

from .policy import (
    SEEDS,
    Policy,
    R,
    graphs,
    inputs,
    lexicon,
    oracle,
    positions,
    restrict,
)


def acyclic(rng, batch, depth):
    g = graphs(rng, batch, depth + 4)
    ids = rng.random((batch, g.cast)).argsort(1)
    rows, last = positions(g)
    verb = g.path[:, 0]
    for j in range(depth):
        at = last[rows, ids[:, j], verb]
        g.target[rows, at] = ids[:, j + 1]
        verb = (verb + 1 + g.form[rows, at]) % R
    return replace(g, start=ids[:, 0])


def paired(rng, batch):
    a = restrict(graphs(rng, batch, 14))
    rows, last = positions(a)
    verb = a.path[:, 0]
    at = last[rows, a.start, verb]
    a.form[rows, at] = 1 - verb % 2
    b = replace(a, form=a.form.copy())
    b.form[rows, at] = verb % 2
    return a, b


@torch.no_grad()
def assess(model, g, book, depth):
    y = oracle(g, depth)
    p = model(*inputs(g, book, depth, "cuda"))
    people, verbs = p.sum(3).argmax(2).cpu().numpy(), p.sum(2).argmax(2).cpu().numpy()
    person = people == y[:, :, 0]
    relation = verbs == y[:, :, 1]
    truth = p[:, -1].cpu().numpy()[np.arange(len(y)), y[:, -1, 0], y[:, -1, 1]]
    row = {
        "n": len(y),
        "first_person": int(person[:, 0].sum()),
        "first_verb": int(relation[:, 0].sum()),
        "endpoint": int(person[:, -1].sum()),
        "person_trace": int(person.all(1).sum()),
        "joint_trace": int((person & relation).all(1).sum()),
        "joint_probability": float(truth.mean()),
    }
    for control in ("fixed", "shuffle"):
        output = model(*inputs(g, book, depth, "cuda"), control=control)
        row[control] = int(
            (output[:, -1].sum(-1).argmax(1).cpu().numpy() == y[:, -1, 0]).sum()
        )
    return row


def run(folder):
    env = environment()
    text, sha = tiny_shakespeare_bytes("train", offline=True)
    book = lexicon(bytes(text.tolist()))
    rng = np.random.default_rng(15151)
    long = acyclic(rng, 512, 24)
    observed, unseen = paired(rng, 1024)
    report = {"environment": env, "cases": {}}
    for seed in SEEDS:
        for base in ("policy", "holdout"):
            name = f"{base}_{seed}"
            meta = json.loads((folder / (name + ".json")).read_text())
            path = folder / (name + ".pt")
            if meta["sha256"] != _file_sha256(path) or meta["train_sha256"] != sha:
                raise ValueError(name)
            model = Policy().cuda()
            model.load_state_dict(
                torch.load(path, map_location="cuda", weights_only=True)
            )
            model.eval()
            cases = {
                "observed": assess(model, observed, book, 3),
                "excluded": assess(model, unseen, book, 3),
            }
            if base == "policy":
                cases["acyclic"] = assess(model, long, book, 24)
            report["cases"][name] = cases
            print(name, cases.get("acyclic", cases["excluded"]), flush=True)
    write_json(folder / "stress.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    run(p.parse_args().folder)

"""Train on frozen predictions and select once on a separate validation tail."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from typing import NamedTuple

import torch
from pure_f4_delta_ssm_v1_3.benchmark_train import _file_sha256
from pure_f4_delta_ssm_v1_3.data import tiny_shakespeare_bytes
from pure_f4_delta_ssm_v1_3.lean_quality import environment, write_json

from ...train import SEEDS
from ..memory import encode
from ..sample import load_models
from ..score import header_mask
from ..train import digest
from .gate import FEATURES, coefficients, features, fit, mix

HERE = Path(__file__).resolve().parent
BASES = ("bare", "exact", "learned", "error")
CANDIDATES = (
    "train_evidence",
    "temperature",
    "static",
    "confidence",
    "evidence",
    "cautious15",
    "cautious40",
)


class Bank(NamedTuple):
    b: torch.Tensor
    exact: torch.Tensor
    p: torch.Tensor
    e: torch.Tensor
    f: torch.Tensor
    y: torch.Tensor
    miss: torch.Tensor
    header: torch.Tensor


def parent_files(folder, seed):
    paths = [folder / f"{kind}_{seed}.pt" for kind in ("learned", "error")]
    hashes = [_file_sha256(p) for p in paths]
    previous = json.loads((HERE.parent / "artifacts/test_errors.json").read_text())[
        "rows"
    ]
    row = next(r for r in previous if r["seed"] == seed)
    if hashes != [
        v["checkpoint_sha256"] for v in row["training"] if v["kind"] != "fixed"
    ]:
        raise ValueError("retriever does not match original experiment")
    return hashes


@torch.no_grad()
def collect(models, data, length=4096, start=0, count=None):
    model, policy, key, error = models
    windows = data.unfold(0, length + 1, length)
    count = len(windows) - start if count is None else count
    if start < 0 or count < 1 or start + count > len(windows):
        raise ValueError("missing windows")
    pieces = []
    first = 1 + start * length
    mask = header_mask(bytes(data.tolist()))[first : first + length * count].reshape(
        -1, length
    )
    for xy, head in zip(
        windows[start : start + count].split(1 if length == 4096 else 8),
        mask.split(1 if length == 4096 else 8),
        strict=True,
    ):
        x, y = xy[:, :-1].cuda(), xy[:, 1:].cuda()
        h, b, exact, match = encode(model, x, policy)
        p = key.read(h, x, b, exact)
        e = error.read(h, x, p)
        options = match.alternatives
        hit = ((options[..., 0] == y[..., None]) & (options[..., 1] > 0)).any(-1)
        pieces.append(Bank(b, exact, p, e, features(b, p, e), y, ~hit, head.cuda()))
    return Bank(*(torch.cat(v).flatten(0, 1) for v in zip(*pieces, strict=True)))


@torch.no_grad()
def summarize(bank, weights):
    b, exact, p, e, f, y, miss, header = bank
    masks = {
        "all": torch.ones_like(header),
        "headers": header,
        "body": ~header,
        "miss": miss & ~header,
        "hit": ~miss & ~header,
    }
    out = {
        "target_sha256": digest(y),
        "counts": {k: int(m.sum()) for k, m in masks.items()},
        "arms": {},
    }
    original = e.argmax(-1) == y
    for name in (*BASES, *weights):
        abc = None
        if name in BASES:
            lp = (b, exact, p, e)[BASES.index(name)]
        else:
            abc = coefficients(f, weights[name])
            lp = mix(b, p, e, abc).log_softmax(-1)
        loss = -lp.gather(1, y[:, None]).squeeze(1) / math.log(2)
        ok = lp.argmax(-1) == y
        row = {}
        for k, m in masks.items():
            row[k] = {
                "bpb": float(loss[m].double().mean()),
                "correct": int((ok & m).sum()),
                "gains": int((ok & ~original & m).sum()),
                "losses": int((~ok & original & m).sum()),
            }
            if abc is not None:
                row[k]["coefficients"] = abc[m].mean(0).tolist()
        out["arms"][name] = row
    return out


def train(root, folder, out):
    env = environment()
    valid, vsha = tiny_shakespeare_bytes("validation", offline=True)
    train, tsha = tiny_shakespeare_bytes("train", offline=True)
    rows = []
    if len(valid.unfold(0, 4097, 4096)) != 13:
        raise ValueError("wrong validation split")
    for seed in SEEDS:
        parents = parent_files(folder, seed)
        models = load_models(root, folder, seed)
        weights = {}
        for data, names in ((train, CANDIDATES[:1]), (valid, CANDIDATES[1:])):
            bank = collect(models, data, count=8)
            for name in names:
                kind = "evidence" if name.startswith(("train", "cautious")) else name
                extra = {"cautious15": 0.15, "cautious40": 0.4}.get(name, 0.0)
                weights[name] = fit(
                    bank.b,
                    bank.p,
                    bank.e,
                    bank.f,
                    bank.y,
                    bank.miss & ~bank.header,
                    kind,
                    extra,
                )
            del bank
        scores = summarize(collect(models, valid, start=9), weights)
        print(
            seed,
            {
                k: [round(v[s]["bpb"], 6) for s in ("all", "body", "miss")]
                for k, v in scores["arms"].items()
            },
            flush=True,
        )
        rows.append(
            {
                "seed": seed,
                "parents": parents,
                "scores": scores,
                "weights": {k: v.tolist() for k, v in weights.items()},
            }
        )

    def value(name, group):
        return mean(r["scores"]["arms"][name][group]["bpb"] for r in rows)

    adaptive = [k for k in CANDIDATES if k not in ("temperature", "static")]
    eligible = [
        k
        for k in adaptive
        if all(value(k, g) <= value("error", g) + 0.002 for g in ("all", "body"))
    ]
    choice = min(
        eligible or adaptive, key=lambda k: value(k, "miss" if eligible else "body")
    )
    print("eligible", eligible, "selected", choice, flush=True)
    write_json(
        out / "fit.json",
        {
            "environment": env,
            "train_sha256": tsha,
            "validation_sha256": vsha,
            "features": FEATURES,
            "eligible": eligible,
            "choice": choice,
            "rows": rows,
        },
    )


def load(out, folder, seed):
    data = json.loads((out / "fit.json").read_text())
    r = next(r for r in data["rows"] if r["seed"] == seed)
    if (
        r["parents"] != parent_files(folder, seed)
        or tuple(data["features"]) != FEATURES
    ):
        raise ValueError("gate parents or features")
    return data["choice"], {
        k: torch.tensor(v, device="cuda") for k, v in r["weights"].items()
    }


def fingerprint(out):
    return hashlib.sha256(
        (out / "fit.json").read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()


def paths():
    parser = argparse.ArgumentParser(description=__doc__)
    for p in ("root", "folder", "out"):
        parser.add_argument(p, type=Path)
    return parser


if __name__ == "__main__":
    args = paths().parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    train(args.root, args.folder, args.out)

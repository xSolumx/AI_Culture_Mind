"""Independent play and Tiny Shakespeare comparisons for frozen trust gates."""

import hashlib
import json
import math
from statistics import mean

import torch
from pure_f4_delta_ssm_v1_3.data import tiny_shakespeare_bytes
from pure_f4_delta_ssm_v1_3.lean_quality import environment, write_json

from ...train import SEEDS
from ..memory import encode
from ..sample import load_models
from ..score import contrasts
from .gate import coefficients, features, mix
from .plays import prepare
from .study import BASES, collect, fingerprint, load, paths, summarize


def all_weights(folder, out, seed):
    choice, w = load(out, folder, seed)
    record = json.loads((out / "controls.json").read_text())
    if record["fit_sha256"] != fingerprint(out):
        raise ValueError("mismatched controls")
    extra = next(r for r in record["rows"] if r["seed"] == seed)
    w.update({k: torch.tensor(v, device="cuda") for k, v in extra["weights"].items()})
    return choice, w


@torch.inference_mode()
def reply_loss(models, weights, tokens):
    m, policy, key, error = models
    x, y = tokens[:, :-1], tokens[:, 512:]
    h, b, exact, _ = encode(m, x, policy)
    p = key.read(h, x, b, exact)
    e = error.read(h, x, p, start=511)
    b, exact, p = (t[:, 511:] for t in (b, exact, p))
    f = features(b, p, e)
    result = []
    for k in (*BASES, *weights):
        if k in BASES:
            lp = (b, exact, p, e)[BASES.index(k)]
        else:
            lp = mix(b, p, e, coefficients(f, weights[k])).log_softmax(-1)
        result.append(-lp.gather(-1, y[..., None]).squeeze(-1) / math.log(2))
    return torch.stack(result, dim=-1)


def contrasts_score(models, weights, data, pairs, swap):
    """For each reply, compare its own and the other history. Nothing across batches."""
    if not pairs:
        raise ValueError("no contrast pairs")
    scores = []
    names = (*BASES, *weights)
    for i in range(0, len(pairs), 8):
        rows = []
        lengths = []
        for pair in pairs[i : i + 8]:
            if swap:
                a, n, b, m = pair
                group = ((a, b, n), (b, a, m))
            else:
                group = (pair,)
            for real, other, size in group:
                for end in (real, other):
                    rows.append(
                        torch.cat(
                            (
                                data[end - 512 : end],
                                data[real : real + size],
                                data.new_zeros(64 - size),
                            )
                        )
                    )
                    lengths.append(size)
        loss = reply_loss(models, weights, torch.stack(rows).cuda())
        n = torch.tensor(lengths, device="cuda")
        mask = torch.arange(64, device="cuda")[None] < n[:, None]
        scores.append(((loss * mask[..., None]).sum(1) / n[:, None]).cpu())
    z = torch.cat(scores).double().view(len(pairs), 2 if swap else 1, 2, len(names))
    delta = (z[:, :, 1] - z[:, :, 0]).sum(1)
    rows = {}
    for j, k in enumerate(names):
        diffs = delta[:, j].tolist()
        rows[k] = {
            "n": len(diffs),
            "wins": sum(x > 0 for x in diffs),
            "margin": mean(diffs),
            "genuine": float(z[:, :, 0, j].mean()),
            "deltas": diffs,
        }
    return rows


def evaluate(root, folder, out):
    env = environment()
    parts = [
        tiny_shakespeare_bytes(k, offline=True)[0]
        for k in ("train", "validation", "test")
    ]
    tiny = bytes(torch.cat(parts).tolist())
    data = parts[-1]
    cases = contrasts(bytes(data.tolist()))
    inputs = {"tiny": (data, {"original": cases})}
    studies = {
        "tiny": {
            "test_sha256": hashlib.sha256(bytes(data.tolist())).hexdigest(),
            "cases": {"original": cases},
            "rows": [],
        }
    }
    for name, text, meta, groups in prepare(out / "source", tiny):
        if meta["shared12"]:
            raise ValueError("inspect overlap")
        inputs[name] = torch.tensor(list(text)), groups
        studies[name] = {"source": meta, "cases": groups, "rows": []}
    for seed in SEEDS:
        choice, w = all_weights(folder, out, seed)
        models = load_models(root, folder, seed)
        for name, (data, groups) in inputs.items():
            row = {"seed": seed}
            for length in [4096, 256] if name == "tiny" else [4096]:
                row[str(length)] = summarize(collect(models, data, length), w)
            row["dialogue"] = {}
            for k, pairs in groups.items():
                row["dialogue"][k] = contrasts_score(
                    models, w, data, pairs, k != "original"
                )
            print(
                name,
                seed,
                [
                    (
                        k,
                        round(row["4096"]["arms"][k]["body"]["bpb"], 6),
                        row["4096"]["arms"][k]["miss"]["correct"],
                        next(iter(row["dialogue"].values()))[k]["wins"],
                    )
                    for k in ("error", "temperature", "static40", choice, "cautious100")
                ],
                flush=True,
            )
            studies[name]["rows"].append(row)
    write_json(
        out / "evaluation.json",
        {
            "environment": env,
            "fit_sha256": fingerprint(out),
            "choice": choice,
            "studies": studies,
        },
    )


if __name__ == "__main__":
    a = paths().parse_args()
    evaluate(a.root, a.folder, a.out)

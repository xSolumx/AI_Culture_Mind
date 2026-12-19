"""Train and intervene on the small controlled attribution model on SM75."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from pure_f4_delta_ssm_v1_3.benchmark_train import _file_sha256, _seed_all
from pure_f4_delta_ssm_v1_3.data import tiny_shakespeare_bytes
from pure_f4_delta_ssm_v1_3.lean_quality import environment, write_json

from .state import Bind
from .stories import VERBS, VOCAB, forks, lexicon, random_graph

SEEDS = (3109, 3119, 3137)


def save(folder, name, net):
    path = folder / (name + ".pt")
    with path.open("xb") as f:
        torch.save(net.state_dict(), f)
    return _file_sha256(path)


def words(ids):
    return " ".join(VOCAB[i] for i in ids)


@torch.no_grad()
def measure(model, book):
    rng = np.random.default_rng(7721)
    model.eval()

    def read(data, reset=False):
        p = model(*data.inputs(book, "cuda"), reset=reset).cpu().numpy()
        return p.argmax(2), p.max(2)

    def stats(data):
        y = data.truth()
        ans, conf = read(data)
        hit = ans == y
        known = y[:, -1] != data.cast
        return {
            "n": len(y),
            "correct": int(hit[:, -1].sum()),
            "known": int(known.sum()),
            "correct_known": int(hit[known, -1].sum()),
            "whole_path": int(hit.all(1).sum()),
            "mean_confidence": float(conf[:, -1].mean()),
        }

    graphs = {}
    for depth in (1, 2, 3, 6, 12, 24):
        graphs[str(depth)] = stats(random_graph(rng, 512, 14, depth, depth > 1))
    pairs = {}
    for depth, cut in [
        (3, 0),
        (3, 1),
        (3, 2),
        (6, 0),
        (6, 3),
        (6, 5),
        (12, 0),
        (12, 6),
        (12, 11),
    ]:
        a, b, c, d = forks(rng, 256, depth, cut)
        x, y = a.truth(), b.truth()
        h, k, i, j = [read(t)[0] for t in (a, b, c, d)]

        def both(s, t, x=x, y=y):
            return int(((s[:, -1] == x[:, -1]) & (t[:, -1] == y[:, -1])).sum())

        def joint(data, other, reset=False):
            return both(read(data, reset)[0], read(other, reset)[0])

        pairs[f"{depth}/{cut + 1}"] = {
            "n": len(x),
            "both": both(h, k),
            "both_traces": int(((h == x) & (k == y)).all(1).sum()),
            "reset": joint(a, b, True),
            "oldest": joint(a.reverse(), b.reverse()),
            "irrelevant_correct": int((i[:, -1] == x[:, -1]).sum()),
            "restated_correct": int((j[:, -1] == x[:, -1]).sum()),
        }
        if (depth, cut) == (3, 1):

            def show(data, answers):
                names, tokens = data.surface(book)
                return {
                    "events": [
                        [int(s), int(t), words(w)]
                        for (s, t), w in zip(names[0], tokens[0], strict=True)
                    ],
                    "prediction": answers[0].tolist(),
                    "gold": data.truth()[0].tolist(),
                }

            example = {
                "start": int(a.start[0]),
                "verbs": [VERBS[v] for v in a.path[0]],
                "original": show(a, h),
                "edited": show(b, k),
            }
    return {"graphs": graphs, "pairs": pairs, "example": example}


def run(folder):
    env = environment()
    folder.mkdir(parents=True, exist_ok=True)
    train, sha = tiny_shakespeare_bytes("train", offline=True)
    book = lexicon(bytes(train.tolist()))
    for seed in SEEDS:
        _seed_all(seed)
        rng = np.random.default_rng(seed)
        model = Bind(len(VOCAB), len(VERBS)).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=0.005)
        curve = []
        start = time.monotonic()
        for step in range(450):
            batch = random_graph(rng, 64, 7, 1 + step % 3)
            answer = torch.as_tensor(batch.truth()[:, -1], device="cuda")
            prob = model(*batch.inputs(book, "cuda"))[:, -1]
            loss = -prob.gather(1, answer[:, None]).clamp_min(1e-15).log().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step in (2, 29, 89, 224, 449):
                curve.append(
                    [
                        step + 1,
                        float(loss.detach()),
                        float((prob.argmax(1) == answer).float().mean()),
                    ]
                )
        torch.cuda.synchronize()
        name = f"bind_{seed}"
        info = {
            "seed": seed,
            "environment": env,
            "train_sha256": sha,
            "steps": step + 1,
            "curve": curve,
            "seconds": time.monotonic() - start,
            "params": sum(p.numel() for p in model.parameters()),
            "sha256": save(folder, name, model),
        }
        result = measure(model, book)
        print(name, curve[-1], result["pairs"]["12/1"], flush=True)
        write_json(folder / (name + ".json"), dict(**info, **result))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    run(ap.parse_args().folder)

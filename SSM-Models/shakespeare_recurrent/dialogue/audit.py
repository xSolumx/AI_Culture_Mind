"""Descriptive follow-up. Both speaker identities fixed and per-byte interventions."""

import argparse
from pathlib import Path

import torch
from pure_f4_delta_ssm_v1_3.data import tiny_shakespeare_bytes
from pure_f4_delta_ssm_v1_3.lean_quality import write_json

from ..train import SEEDS
from .memory import encode
from .sample import load_models
from .score import contrasts, header_mask, turns


def paired_speakers(text):
    result = []
    for a, b, _ in contrasts(text):
        left, right = [turns(text[i - 512 : i]) for i in (a, b)]
        if left[-1][2] != right[-1][2]:
            raise ValueError("different speakers")
        if min(len(left), len(right)) >= 2 and left[-2][2] == right[-2][2]:
            result.append(a)
    return result


@torch.inference_mode()
def inspect(models, data):
    model, policy, key, error = models
    text = bytes(data.tolist())
    header = header_mask(text)
    counts = {}
    examples = {}
    for i, xy in enumerate(data.unfold(0, 4097, 4096)):
        x, y = xy[None, :-1].cuda(), xy[None, 1:].cuda()
        start = i * 4096
        body = ~header[start + 1 : start + 4097].cuda()[None]
        h, bare, base, match = encode(model, x, policy)
        p, meta = key.read(h, x, bare, base, details=True)
        same = key.read(h, x, bare, base, mode="same")
        scores = error.read(h, x, p)
        same_scores = error.read(h, x, same, mode="same")
        options = match.alternatives
        missed = ~((options[..., 0] == y[..., None]) & (options[..., 1] > 0)).any(-1)
        for group, mask in (
            ("all", body),
            ("miss", body & missed),
            ("hit", body & ~missed),
        ):
            totals = counts.setdefault(group, {"n": 0})
            totals["n"] += int(mask.sum())
            for kind, a, b in (
                ("exact_to_full", base, scores),
                ("same_to_full", same_scores, scores),
                ("same_to_pointer", same, p),
            ):
                before = a.argmax(-1) == y
                after = b.argmax(-1) == y
                row = totals.setdefault(kind, {"gains": 0, "losses": 0})
                row["gains"] += int((~before & after & mask).sum())
                row["losses"] += int((before & ~after & mask).sum())
        # Select by magnitude in both directions. These are examples, not a separate test.
        top = meta[..., 3].long()
        cross = x.gather(1, top) != x
        chosen = x.gather(1, (top + 1).clamp_max(4095))
        gain = (p - same).gather(2, y[..., None]).squeeze(2) / torch.log(
            torch.tensor(2.0, device=x.device)
        )
        for label, sign, rule in (
            ("helped", 1, chosen == y),
            ("hurt", -1, chosen != y),
        ):
            objective = (sign * gain).masked_fill(
                ~(body & cross & rule & (meta[..., 2] > 0.01)), -torch.inf
            )
            val, j = objective.flatten().max(0)
            if (
                val <= 0
                or label in examples
                and val <= abs(examples[label]["gain_bits"])
            ):
                continue
            idx = int(j)
            src = int(top[0, idx])
            examples[label] = {
                "offset": start + idx,
                "source": start + src,
                "prior_context": text[
                    start + max(src - 48, 0) : start + src + 1
                ].decode(),
                "prior_successor": chr(int(chosen[0, idx])),
                "current_context": text[
                    start + max(idx - 48, 0) : start + idx + 1
                ].decode(),
                "successor": chr(int(y[0, idx])),
                "gain_bits": float(gain[0, idx]),
                "pointer_weight": float(meta[0, idx, 2]),
                "missed": bool(missed[0, idx]),
            }
    return {"top_changes": counts, "examples": examples}


def run(root, folder):
    test, sha = tiny_shakespeare_bytes("test", offline=True)
    rows = []
    for seed in SEEDS:
        row = inspect(load_models(root, folder, seed), test)
        rows.append({"seed": seed, **row})
        print(seed, row["top_changes"]["miss"], flush=True)
    write_json(
        folder / "audit.json",
        {
            "test_sha256": sha,
            "both_speakers": paired_speakers(bytes(test.tolist())),
            "rows": rows,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    run(a.root, a.folder)

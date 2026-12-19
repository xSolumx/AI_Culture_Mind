"""Post hoc. Hold adaptive parameters fixed, change only when or where they read."""

import json
import math
import sys
from pathlib import Path

import torch
from pure_f4_delta_ssm_v1_3.lean_quality import write_json

from ...train import SEEDS
from ..memory import capture
from ..plan.model import WINDOW
from ..plan.score import index
from ..score import turns
from ..train import model_pair
from .corpus import plays
from .evaluate import compact, label_masks
from .train import load


def split_at(prefix):
    # Input j is paired with observed byte j+1. Keep latest speaker, speech and next header.
    parts = turns(prefix)
    # A 512-byte cut can leave just the second newline before a complete label.
    # The source parser guarantees that the previous name fits in this window.
    if len(parts) == 1 and prefix.startswith(b"\n") and len(turns(prefix[1:])) == 2:
        return 0
    if len(parts) < 2 or parts[-1][1] != WINDOW:
        raise ValueError("missing header")
    return max(0, parts[-2][0] - 1)


def inside_word(inputs):
    # Visible previous byte only. True at the end of a word too.
    return ((inputs >= 65) & (inputs <= 90)) | ((inputs >= 97) & (inputs <= 122))


@torch.inference_mode()
def score(base, read, text, body, group):
    triples = list(index(group, True))
    blocks = {}
    totals = {}
    for first in range(0, len(triples), 24):
        batch = triples[first : first + 24]
        nums = torch.tensor([n for _, _, n in batch], device="cuda")
        prefixes = [text[b - WINDOW : b] for _, b, _ in batch]
        suffix = torch.tensor(
            [list(body[a][:n]) + [0] * (64 - n) for a, _, n in batch], device="cuda"
        )
        begin = torch.tensor([split_at(p) for p in prefixes], device="cuda")
        late = torch.arange(WINDOW - 1, device="cuda")[None, :] >= begin[:, None]
        seq = torch.cat(
            [torch.tensor([list(p) for p in prefixes], device="cuda"), suffix[:, :-1]],
            1,
        )
        with capture(base) as buf:
            logits = base(seq)["logits"][:, WINDOW - 1 :]
        keys, h = buf[0][:, : WINDOW - 1], buf[0][:, WINDOW - 1 :]
        values = seq[:, 1:WINDOW]
        active = inside_word(seq[:, WINDOW - 1 :])[:, :, None]
        all_read = read(h, keys, values, adaptive=True)
        fixed = read(h, keys, values, adaptive=False)
        latest = read(h, keys, values, adaptive=True, mask=late)
        variants = {
            "all": all_read,
            "fixed_query": fixed,
            "after_letter": torch.where(active, all_read, fixed),
            "after_boundary": torch.where(active, fixed, all_read),
            "latest_only": latest,
            "latest_after_letter": torch.where(active, latest, all_read),
            "latest_after_boundary": torch.where(active, all_read, latest),
            "earlier_only": read(h, keys, values, adaptive=True, mask=~late),
            "none": read(h, keys, values, adaptive=True, mask=torch.zeros_like(late)),
            "rotate_values": read(h, keys, values.roll(97, dims=1), adaptive=True),
        }
        valid = torch.arange(64, device="cuda")[None] < nums[:, None]
        splits = label_masks(torch.cat((seq, suffix[:, -1:]), 1), valid)
        totals.setdefault("counts", []).append(
            torch.stack([mask[::2].sum(1) for mask in splits.values()], 1)
        )
        for name, correction in variants.items():
            z = (logits + correction).log_softmax(-1)
            losses = -z.gather(-1, suffix[:, :, None]).squeeze(-1) / math.log(2)
            if name in ("all", "latest_only", "none"):
                totals.setdefault(name, []).append(
                    torch.stack(
                        [(losses * mask).double().sum(1) for mask in splits.values()], 1
                    )
                )
            blocks.setdefault(name, []).append((losses * valid).sum(1) / nums)
    # Aggregate genuine bit totals and unnormalized swap margins by position.
    positions = {"counts": torch.cat(totals.pop("counts")).sum(0).tolist()}
    for k, t in totals.items():
        v = torch.cat(t).view(-1, 2, 2, 3)
        positions[k] = [
            v[:, :, 0].sum((0, 1)).tolist(),
            (v[:, :, 1] - v[:, :, 0]).sum((0, 1)).tolist(),
        ]
    return {k: compact(torch.cat(t)) for k, t in blocks.items()}, positions


def run(root, out):
    data = list(plays(out / "source"))
    primary = json.loads((out / "audit.json").read_text())["studies"]
    extra = {}
    for seed in SEEDS:
        m, _, _ = model_pair(root, seed)
        read = load(out, seed)["adaptive"]
        for name, text, body, study in data:
            rows = primary[name]
            record = next(r for r in rows["rows"] if r["seed"] == seed)
            for kind, group in study["cases"].items():
                if [list(pair) for pair in group] != rows["cases"][kind]:
                    raise ValueError("pairs changed")
                result, positions = score(m, read, text, body, group)
                old = torch.tensor(record[kind]["language"]["adaptive"])
                torch.testing.assert_close(
                    torch.tensor(result["all"]), old, rtol=0, atol=1e-5
                )
                extra.setdefault(name, {}).setdefault(kind, []).append(
                    {"seed": seed, "results": result, "positions": positions}
                )
            print(seed, name, flush=True)
    write_json(out / "regions.json", extra)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))

"""Test whether learned suffix selection still helps a frozen Shakespeare student."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

from .benchmark_train import _file_sha256, _seed_all
from .data import tiny_shakespeare_bytes
from .dynamic_eval import policy_examples, score_text
from .dynamic_keys import SuffixPolicy
from .lean_quality import environment, revision, write_json
from .trefoil_benchmark import SEEDS
from .trefoil_train import restore


def train_policy(model, train, seed):
    rng = torch.Generator().manual_seed(seed + 31000)
    starts = torch.randint(len(train) - 256, (384,), generator=rng)
    bank = []
    for batch in starts.split(8):
        xy = train[batch[:, None] + torch.arange(257)].cuda()
        bank.append(policy_examples(model, xy[:, :-1], xy[:, 1:], last=False))
    text = torch.cat(bank)
    opt = torch.optim.AdamW(model.policy.parameters(), lr=0.012)
    for _ in range(500):
        rows = text[torch.randint(len(text), (768,), device="cuda")]
        weights = model.policy.weights(rows[:, :-7])
        copies = weights[:, 1:].masked_fill(rows[:, -6:] == 0, -torch.inf)
        loss = -torch.cat((weights[:, :1] + rows[:, -7:-6], copies), -1).logsumexp(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return dict(eligible=len(text), train_targets=384*256, optimizer_steps=500,
                synthetic_targets=0, final_loss=float(loss.detach()))


def windows(stream, length):
    for xy in stream.unfold(0, length + 1, length).split(8 if length == 256 else 1):
        yield xy[:, :-1], xy[:, 1:]


def evaluate_keys(root):
    head, env = revision(), environment()
    train, train_hash = tiny_shakespeare_bytes("train", offline=True)
    valid, valid_hash = tiny_shakespeare_bytes("validation", offline=True)
    results = {}
    for seed in SEEDS:
        backbone = restore(root / "cohort", "student", seed).requires_grad_(False)
        _seed_all(seed)
        model = SimpleNamespace(backbone=backbone, select_length=True, policy=SuffixPolicy().cuda())
        info = train_policy(model, train, seed)
        model.policy.eval()
        scores = {str(n): score_text(model, windows(valid, n)) for n in (256, 4096)}
        results[seed] = dict(calibration=info, validation=scores,
                             student_sha256=_file_sha256(root / "cohort" / f"student_{seed}.pt"))
        print(seed, scores, flush=True)
    if head != revision():
        raise RuntimeError("checkout drift")
    write_json(root / "keys.json", dict(revision=head, environment=env, train_sha256=train_hash,
                                       validation_sha256=valid_hash, results=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    evaluate_keys(parser.parse_args().root)

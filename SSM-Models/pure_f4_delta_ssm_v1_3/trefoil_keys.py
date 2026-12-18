"""Test whether learned suffix selection still helps a frozen Shakespeare student."""

import argparse
import json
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


def load_policy(root, name, seed):
    report = json.loads((root / "copy.json").read_text())["results"][f"{name}_{seed}"]
    checkpoint = root / "policies" / f"{name}_{seed}.pt"
    folder, arm = ("cohort", "student") if name == "student" else ("distilled", "mamba3")
    if (_file_sha256(checkpoint) != report["policy_sha256"]
            or _file_sha256(root / folder / f"{arm}_{seed}.pt") != report["base_sha256"]):
        raise ValueError("selector or backbone digest mismatch")
    policy = SuffixPolicy()
    policy.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return policy.cuda().eval()


def evaluate_keys(root):
    head, env = revision(), environment()
    train, train_hash = tiny_shakespeare_bytes("train", offline=True)
    valid, valid_hash = tiny_shakespeare_bytes("validation", offline=True)
    results = {}
    (root / "policies").mkdir()
    for seed, name in [(seed, name) for seed in SEEDS for name in ("student", "distilled")]:
        folder, arm = ("cohort", "student") if name == "student" else ("distilled", "mamba3")
        backbone = restore(root / folder, arm, seed).requires_grad_(False)
        _seed_all(seed)
        model = SimpleNamespace(backbone=backbone, select_length=True, policy=SuffixPolicy().cuda())
        info = train_policy(model, train, seed)
        model.policy.eval()
        scores = {str(n): score_text(model, windows(valid, n)) for n in (256, 4096)}
        file = root / "policies" / f"{name}_{seed}.pt"
        with file.open("xb") as handle:
            torch.save(model.policy.state_dict(), handle)
        results[f"{name}_{seed}"] = dict(calibration=info, validation=scores,
            policy_sha256=_file_sha256(file), base_sha256=_file_sha256(root / folder / f"{arm}_{seed}.pt"))
        print(name, seed, scores, flush=True)
    if head != revision():
        raise RuntimeError("checkout drift")
    write_json(root / "copy.json", dict(revision=head, environment=env, train_sha256=train_hash,
                                       validation_sha256=valid_hash, results=results))


def measure_keys(root):
    from .trefoil_benchmark import measure
    head, env = revision(), environment()
    stream, digest = tiny_shakespeare_bytes("validation", offline=True)
    results = {}
    for seed in SEEDS:
        for name in (("distilled", "student") if seed == 3119 else ("student", "distilled")):
            folder, arm = ("cohort", "student") if name == "student" else ("distilled", "mamba3")
            model = restore(root / folder, arm, seed)
            policy = load_policy(root, name, seed)
            result = measure(model, stream, fused=name == "student", policy=policy)
            results[f"{name}_{seed}"] = result
            print(name, seed, result["median_decode_ms"], result["top_changes"], flush=True)
    if head != revision():
        raise RuntimeError("checkout drift")
    write_json(root / "copy_time.json", dict(revision=head, environment=env,
                                             validation_sha256=digest, rows=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    (measure_keys if args.timing else evaluate_keys)(args.root)

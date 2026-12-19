"""Exploratory plan injection into the real frozen second LSTM during response generation."""

import json
import math
import sys
from pathlib import Path
from typing import NamedTuple

import torch
from pure_f4_delta_ssm_v1_3.benchmark_train import _file_sha256, _seed_all
from pure_f4_delta_ssm_v1_3.lean_quality import environment, write_json
from torch import nn
from torch.nn import functional as F

from ...train import SEEDS
from ..plan.model import SPAN, WINDOW, contexts
from ..plan.score import index
from ..plan.train import load_planner, tiny
from ..train import digest, model_pair
from .corpus import plays
from .evaluate import compact, flip
from .train import PLAN, load


class Cache(NamedTuple):
    first: torch.Tensor
    earlier: torch.Tensor
    hidden: torch.Tensor
    cell: torch.Tensor


@torch.no_grad()
def cache(m, ids):
    a, _ = m.first(m.enter(m.embedding(ids)))
    prev = a[:, : WINDOW - 1]
    b, (h, c) = m.second(m.middle(prev))
    return Cache(
        a[:, WINDOW - 1 :].contiguous(),
        (prev + b)[:, 1 - m.window :].contiguous(),
        h[0],
        c[0],
    )


class Conditioning(nn.Module):
    def __init__(self, use_plan):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(192))
        self.proj = nn.Linear(64, 192, bias=False) if use_plan else None
        if self.proj is not None:
            nn.init.zeros_(self.proj.weight)

    def forward(self, z):
        return self.bias if self.proj is None else self.bias + self.proj(z * 8)[:, None]


def decode(m, state, shift):
    a, earlier, hidden, cell = state
    b, _ = m.second(
        m.middle(a) + shift, (hidden[None].contiguous(), cell[None].contiguous())
    )
    x = a + b
    seq = torch.cat((earlier, x), 1)
    start = earlier.size(1)
    pos = torch.arange(seq.size(1), device=x.device)
    theta = (pos + WINDOW - 1 - start)[:, None] * m.freq
    q, k, v = [
        u.reshape(len(x), len(pos), -1, 32).transpose(1, 2)
        for u in m.qkv(m.norm(seq)).split((192, 64, 64), dim=-1)
    ]

    def rotate(z):
        u, v = z.chunk(2, -1)
        return torch.cat(
            (u * theta.cos() - v * theta.sin(), v * theta.cos() + u * theta.sin()), -1
        )

    d = pos[start:, None] - pos
    read = F.scaled_dot_product_attention(
        rotate(q)[:, :, start:],
        rotate(k).repeat_interleave(3, 1),
        v.repeat_interleave(3, 1),
        attn_mask=(d >= 0) & (d < m.window),
    )
    x = x + m.proj(read.transpose(1, 2).reshape_as(x))
    left, gate = m.up(m.ff(x)).chunk(2, -1)
    return F.linear(m.final(x + m.down(left * F.silu(gate))), m.embedding.weight)


@torch.no_grad()
def pack(m, net, stats, mean, rows):
    z = net(contexts(m, [p for p, _, _ in rows], stats), 3) - mean
    y = torch.tensor(
        [list(b[:SPAN]) + [-100] * max(0, SPAN - len(b)) for _, b, _ in rows],
        device="cuda",
    )
    ids = torch.cat(
        (
            torch.tensor([list(p) for p, _, _ in rows], device="cuda"),
            y[:, :-1].clamp_min(0),
        ),
        1,
    )
    states = [cache(m, part) for part in ids.split(32)]
    state = Cache(*(torch.cat(items) for items in zip(*states, strict=True)))
    expected = m(ids[:8])["logits"][:, WINDOW - 1 :]
    actual = decode(m, Cache(*(t[:8] for t in state)), 0)
    torch.testing.assert_close(actual, expected, atol=0.0001, rtol=0.00001)
    return state, z, y, float((expected - actual).abs().max())


def loss(m, head, data, idx, reduction):
    state, z, y, _ = data
    lp = decode(m, Cache(*(t[idx] for t in state)), head(z[idx]))
    return F.cross_entropy(lp.flatten(0, 1), y[idx].flatten(), reduction=reduction)


@torch.no_grad()
def validation(m, head, valid):
    return (
        sum(
            float(loss(m, head, valid, slice(i, i + 32), "sum"))
            for i in range(0, len(valid[2]), 32)
        )
        / int((valid[2] >= 0).sum())
        / math.log(2)
    )


def fit(m, train, valid, seed, schedule, planned):
    _seed_all(seed + 408)
    head = Conditioning(planned).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=0.00025, weight_decay=0.025)
    if m.second.dropout != 0 or any(p.requires_grad for p in m.parameters()):
        raise ValueError("expected frozen, deterministic recurrent stack")
    # cuDNN must retain intermediates for backward through frozen parameters.
    m.second.train()
    curve = []
    for i, idx in enumerate(schedule):
        opt.param_groups[0]["lr"] = 0.00025 * (
            0.55 + 0.45 * math.cos(math.pi * i / len(schedule))
        )
        opt.zero_grad(set_to_none=True)
        obj = loss(m, head, train, idx, "mean")
        obj.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if (i + 1) % 100 == 0:
            curve.append({"step": i + 1, "bpb": validation(m, head, valid)})
    m.eval()
    print(seed, planned, curve[-1], flush=True)
    return head.eval(), curve


@torch.no_grad()
def score(m, heads, z, text, body, cases):
    triples = list(index(cases, True))
    blocks = {}
    for i in range(0, len(triples), 24):
        batch = triples[i : i + 24]
        lengths = torch.tensor([n for _, _, n in batch], device="cuda")
        ids = torch.tensor(
            [
                list(text[b - WINDOW : b] + body[a][:n]) + [0] * (64 - n)
                for a, b, n in batch
            ],
            device="cuda",
        )
        state = cache(m, ids[:, :-1])
        vec = torch.stack([z[b] for _, b, _ in batch])
        variants = {
            "bias": heads["bias"](vec),
            "conditioned": heads["conditioned"](vec),
            "mean": heads["conditioned"](0 * vec),
            "wrong": heads["conditioned"](flip(vec)),
        }
        for k, shift in variants.items():
            logits = decode(m, state, shift)
            cost = F.cross_entropy(
                logits.transpose(1, 2), ids[:, WINDOW:], reduction="none"
            ) / math.log(2)
            mask = torch.arange(64, device="cuda")[None] < lengths[:, None]
            blocks.setdefault(k, []).append((cost * mask).sum(1) / lengths)
    return {k: compact(torch.cat(v)) for k, v in blocks.items()}


def run(root, plans, out):
    tr, sha = tiny("train")
    va, vsha = tiny("validation")
    test = list(plays(out / "source"))
    for seed in SEEDS:
        if any(
            (out / f"state_{k}_{seed}.pt").exists() for k in ("bias", "conditioned")
        ):
            raise FileExistsError("use fresh output")
        m, _, meta = model_pair(root, seed)
        net, stats = load_planner(plans, seed, "jepa3")
        mean = load(out, seed)["mean"]
        report = json.loads((PLAN / f"train_{seed}.json").read_text())
        schedule = torch.randint(
            len(tr), (600, 64), generator=torch.Generator().manual_seed(53400 + seed)
        ).cuda()
        if (
            sha,
            vsha,
            digest(schedule),
            meta["checkpoint_sha256"],
            _file_sha256(plans / f"jepa3_{seed}.pt"),
        ) != (
            report["train_sha256"],
            report["validation_sha256"],
            report["schedule_sha256"],
            report["parent"],
            report["arms"]["jepa3"]["sha256"],
        ):
            raise ValueError("source mismatch")
        train = pack(m, net, stats, mean, tr)
        valid = pack(m, net, stats, mean, va)
        result = {
            "seed": seed,
            "environment": environment(),
            "schedule_sha256": digest(schedule),
            "drift": max(train[-1], valid[-1]),
            "arms": {},
            "scores": {},
        }
        print("drift", seed, result["drift"], flush=True)
        heads = {}
        for name in ("bias", "conditioned"):
            head, curve = fit(m, train, valid, seed, schedule, name == "conditioned")
            heads[name] = head
            path = out / f"state_{name}_{seed}.pt"
            torch.save(head.state_dict(), path)
            result["arms"][name] = {
                "params": sum(p.numel() for p in head.parameters()),
                "curve": curve,
                "sha256": _file_sha256(path),
            }
        del train, valid
        torch.cuda.empty_cache()
        with torch.no_grad():
            for name, text, body, study in test:
                ids = sorted(study["lengths"])
                z = (
                    net(contexts(m, [text[i - WINDOW : i] for i in ids], stats), 3)
                    - mean
                )
                lookup = dict(zip(ids, z, strict=True))
                result["scores"][name] = {
                    k: score(m, heads, lookup, text, body, cases)
                    for k, cases in study["cases"].items()
                }
        write_json(out / f"state_{seed}.json", result)
        print("done", seed, flush=True)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))

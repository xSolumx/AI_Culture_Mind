"""Word-level reply proposals trained from scratch with frozen predicted plans."""

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import torch
from pure_f4_delta_ssm_v1_3.benchmark_train import _file_sha256, _seed_all
from pure_f4_delta_ssm_v1_3.lean_quality import environment, write_json
from torch import nn
from torch.nn import functional as F

from ..score import HEADER
from ..train import model_pair
from .model import contexts
from .train import load_planner, tiny

H = 24
N = 40
TOK = re.compile(rb"[a-z]+(?:'[a-z]+)*|[,.?!;:]")
PAD, UNK, START, END = range(4)


def tokens(x):
    return TOK.findall(HEADER.sub(b" ", x).lower())


def ids(text, vocab):
    return [vocab.get(t, UNK) for t in tokens(text)]


def prefix(text, vocab):
    last = ids(text, vocab)[-H:]
    return [PAD] * (H - len(last)) + last + [START]


class Word(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.emb = nn.Embedding(size, 192, padding_idx=PAD)
        nn.init.normal_(self.emb.weight, std=0.075)
        self.plan = nn.Linear(64, 192, bias=False)
        self.inp = nn.LayerNorm(192)
        self.first = nn.LSTM(192, 192, batch_first=True)
        self.second = nn.LSTM(192, 192, batch_first=True)
        self.middle = nn.LayerNorm(192)
        self.norm = nn.LayerNorm(192)
        self.bias = nn.Parameter(torch.zeros(size))

    def forward(self, x, z, state=None):
        def drop(x):
            return x * F.dropout(torch.ones_like(x[:, :1]), 0.24, self.training)

        h = self.inp(self.emb(x))
        h = h.masked_fill((x == PAD).unsqueeze(2), 0.0)
        if z is not None:
            # Only inject at response boundary. No access to target embeddings.
            h = h + (x == START).unsqueeze(2) * self.plan(z * 8)[:, None]
        a, u = self.first(drop(h), state[0] if state else None)
        b, v = self.second(drop(self.middle(a)), state[1] if state else None)
        features = drop(self.norm(a + b))
        return F.linear(features, self.emb.weight, self.bias), (u, v)


@torch.no_grad()
def prepare(rows, vocab, m, net, stats):
    data = []
    for p, b, _ in rows:
        y = (ids(b, vocab) + [END])[:N]
        data.append(prefix(p, vocab) + y + [PAD] * (N - len(y)))
    plans = net(contexts(m, [p for p, _, _ in rows], stats), 3)
    return torch.tensor(data, device="cuda"), plans


def loss(net, x, plan, reduction):
    lp, _ = net(x[:, :-1], plan)
    return F.cross_entropy(
        lp[:, H:].flatten(0, 1),
        x[:, H + 1 :].flatten(),
        ignore_index=PAD,
        reduction=reduction,
    )


@torch.no_grad()
def validate(net, valid):
    net.eval()
    x, z = valid
    result = {}
    for label, p in (
        ("plan", z),
        ("shifted", z.roll(1, 0)),
        ("zero", torch.zeros_like(z)),
    ):
        value = sum(
            float(loss(net, a, b, "sum"))
            for a, b in zip(x.split(32), p.split(32), strict=True)
        )
        result[label] = value / float((x[:, H + 1 :] != PAD).sum()) / math.log(2)
    return result


def fit(root, out):
    seed = 3109
    path = out / "word_3109.pt"
    if path.exists():
        raise FileExistsError(path)
    train, sha = tiny("train")
    valid, _ = tiny("validation")
    counter = Counter(t for _, b, _ in train for t in tokens(b))
    lex = sorted(t for t, n in counter.items() if n >= 4)
    vocab = {t: i + 4 for i, t in enumerate(lex)}
    m, _, _ = model_pair(root, seed)
    planner, stats = load_planner(out, seed, "jepa3")
    x, z = prepare(train, vocab, m, planner, stats)
    dev = prepare(valid, vocab, m, planner, stats)
    _seed_all(8141)
    net = Word(len(vocab) + 4).cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.04)
    rng = torch.Generator().manual_seed(481)
    log = []
    record = {
        "environment": environment(),
        "seed": seed,
        "init": 8141,
        "train_sha256": sha,
        "planner": _file_sha256(out / "jepa3_3109.pt"),
        "params": sum(p.numel() for p in net.parameters()),
        "vocab": len(vocab),
        "curve": log,
        "n": int((x[:, H + 1 :] != PAD).sum()),
        "validation_n": int((dev[0][:, H + 1 :] != PAD).sum()),
        "unknown": int((dev[0][:, H + 1 :] == UNK).sum()),
    }
    best = math.inf
    for epoch in range(1, 21):
        net.train()
        optimizer.param_groups[0]["lr"] = 0.003 * (
            0.55 + 0.45 * math.cos(math.pi * (epoch - 1) / 20)
        )
        for batch in torch.randperm(len(x), generator=rng).cuda().split(64):
            optimizer.zero_grad(set_to_none=True)
            obj = loss(net, x[batch], z[batch], "mean")
            obj.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
        row = {"epoch": epoch, **validate(net, dev)}
        print(row, flush=True)
        log.append(row)
        if row["plan"] < best:
            best = row["plan"]
            record["epoch"] = epoch
            torch.save(
                {"net": net.state_dict(), "words": [t.decode() for t in lex]}, path
            )
    write_json(out / "word.json", {**record, "sha256": _file_sha256(path)})


def load_word(out, seed, arm):
    if (seed, arm) != (3109, "jepa3"):
        raise ValueError("word proposals require seed 3109 and jepa3")
    record = json.loads((out / "word.json").read_text())
    pt = out / "word_3109.pt"
    if (
        _file_sha256(pt) != record["sha256"]
        or _file_sha256(out / "jepa3_3109.pt") != record["planner"]
    ):
        raise ValueError("wrong word or planner checkpoint")
    state = torch.load(pt, map_location="cpu", weights_only=True)
    vocab = {s.encode(): i + 4 for i, s in enumerate(state["words"])}
    m = Word(len(vocab) + 4)
    m.load_state_dict(state["net"])
    return m.cuda().eval(), vocab


@torch.inference_mode()
def propose(weights, prompt, z, batch, seed, temp):
    from .edit import content

    m, vocab = weights
    rev = {i: t for t, i in vocab.items()}
    x = torch.tensor([prefix(prompt, vocab)], device="cuda")
    logits, state = m(x, z)
    state = tuple(
        tuple(a.expand(-1, batch, -1).contiguous() for a in layer) for layer in state
    )
    logits = logits[:, -1].expand(batch, -1).clone()
    rng = torch.Generator(device="cuda").manual_seed(seed)
    punct = [vocab[bytes([c])] for c in b".!?,:;"]
    bias = torch.zeros_like(logits[0])
    # A soft topic hint, independent of the learned plan.
    bias[[vocab[w] for w in content(prompt) if w in vocab]] = 1.35
    bias[:4] = -torch.inf
    rows = []
    for i in range(20):
        logits += bias
        if i < 4:
            logits[:, punct[:3]] = -torch.inf
        if not i:
            logits[:, punct] = -torch.inf
        else:
            logits.scatter_(1, rows[-1][:, None], -torch.inf)
        noise = torch.empty_like(logits).exponential_(generator=rng)
        token = (logits / temp - noise.log()).argmax(-1)
        rows.append(token)
        logits, state = m(token[:, None], None, state)
        logits = logits[:, 0]
    result = {}
    for idx, row in enumerate(torch.stack(rows, 1).tolist()):
        line = b""
        for k in row:
            if k in punct:
                if not line or line[-1:] in (b",", b":", b";"):
                    break
                line += rev[k]
                if k in punct[:3]:
                    if len(line) <= 96:
                        result.setdefault(line, idx)
                    break
            else:
                w = rev[k]
                if w == b"i" or w.startswith(b"i'") or w == b"o" or not line:
                    w = w[:1].upper() + w[1:]
                line += (b" " if line else b"") + w
    return result


if __name__ == "__main__":
    fit(*map(Path, sys.argv[1:]))

"""Optional speaker selection and word-repeat guard for generated dialogue."""

import argparse
import json
import re
from collections import deque
from pathlib import Path

import torch
from pure_f4_delta_ssm_v1_3.data import tiny_shakespeare_bytes
from pure_f4_delta_ssm_v1_3.lean_quality import write_json
from torch.nn import functional as F

from .score import turns

WORDS = re.compile(rb"[a-z]+(?:'[a-z]+)?")
FEATURES = (
    "open",
    "cast_size_open",
    "rank",
    "last",
    "penultimate",
    "frequency",
    "transition",
    "mentioned",
    "question_reply",
    "length_open",
    "three_back",
    "alternating",
)


def candidates(history, utterance):
    recent = history[-8:][::-1]
    names = list(dict.fromkeys(recent))
    rows = [
        [1, len(names) / 8, 0, 0, 0, 0, 0, 0, 0, min(len(utterance) / 512, 1), 0, 0]
    ]
    query = utterance.lower()
    for name in names:
        rank = recent.index(name)
        frequency = recent.count(name)
        transition = sum(
            recent[j] == recent[0] and recent[j - 1] == name
            for j in range(1, len(recent))
        )
        mentions = any(
            re.search(rb"\b" + re.escape(word) + rb"\b", query)
            for word in WORDS.findall(name.lower())
            if len(word) >= 4
        )
        rows.append(
            [
                0,
                0,
                rank / 8,
                rank == 0,
                rank == 1,
                frequency / 8,
                transition / 4,
                mentions,
                rank == 1 and b"?" in query,
                0,
                rank == 2,
                rank == 1 and len(recent) > 2 and recent[0] == recent[2],
            ]
        )
    return [None, *names], torch.tensor(rows, dtype=torch.float32)


def data_set(text):
    events = turns(text)
    groups = []
    for i in range(1, len(events)):
        offset, _, target = events[i]
        names, feats = candidates(
            [t[2] for t in events[max(i - 8, 0) : i]], text[events[i - 1][1] : offset]
        )
        groups.append((feats, names.index(target) if target in names else 0))
    x = torch.nn.utils.rnn.pad_sequence([g[0] for g in groups], batch_first=True)
    y = torch.tensor([g[1] for g in groups])
    valid = (
        torch.arange(x.size(1))[None]
        < torch.tensor([len(g[0]) for g in groups])[:, None]
    )
    return x, y, valid


def scores(x, valid, w):
    return (x @ w).masked_fill(~valid, -torch.inf)


def fit(folder):
    data, sha = tiny_shakespeare_bytes("train", offline=True)
    x, y, valid = data_set(bytes(data.tolist()))
    w = torch.zeros(len(FEATURES), requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(scores(x, valid, w), y) + 0.0001 * w.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    weights = w.detach()
    data, valsha = tiny_shakespeare_bytes("validation", offline=True)
    vx, vy, vvalid = data_set(bytes(data.tolist()))
    recency = torch.zeros_like(weights)
    recency[2] = -4
    recency[0] = -1
    alt = recency.clone()
    alt[3] = -4
    result = {
        "train_sha256": sha,
        "validation_sha256": valsha,
        "training_transitions": len(y),
        "validation_transitions": len(vy),
        "features": FEATURES,
        "weights": weights.tolist(),
        "validation": {},
    }
    for name, theta in (("recency", recency), ("alternate", alt), ("learned", weights)):
        z = scores(vx, vvalid, theta)
        result["validation"][name] = {
            "correct": int((z.argmax(1) == vy).sum()),
            "nll": float(F.cross_entropy(z, vy)),
        }
    print(result, flush=True)
    write_json(folder / "turns.json", result)


class Director:
    """Explicit output policy. Never sees the current target or future text."""

    def __init__(self, prompt, weights, sample_seed):
        self.weights = weights
        self.rng = torch.Generator().manual_seed(sample_seed + 11117)
        self.text = bytearray(prompt)
        self.prompt_length = len(prompt)
        self.pending = deque()
        self.forced = 0
        self.boundaries = 0
        self.blocked = 0
        self.previous = []
        self.follows = {}
        self.word = bytearray()

    def select(self, scores):
        if self.pending:
            return scores.new_full((1, 1), self.pending.popleft(), dtype=torch.long)
        if self.text.endswith(b"\n\n"):
            events = turns(bytes(self.text))
            if events:
                self.boundaries += 1
                names, features = candidates(
                    [e[2] for e in events], bytes(self.text[events[-1][1] :])
                )
                chosen = int(
                    torch.multinomial(
                        (features @ self.weights).softmax(0), 1, generator=self.rng
                    )
                )
                if chosen:
                    self.forced += 1
                    self.pending.extend(names[chosen] + b":\n")
                    return scores.new_full(
                        (1, 1), self.pending.popleft(), dtype=torch.long
                    )
        return None

    def guard(self, scores):
        if self.word or len(self.previous) < 2:
            return scores
        banned = self.follows.get(tuple(self.previous[-2:]))
        if not banned:
            return scores
        self.blocked += 1
        result = scores.clone()
        for b in banned:
            result[..., b] = -torch.inf
            result[..., b - 32] = -torch.inf
        return result

    def append(self, byte, forced):
        self.text.append(byte)
        if forced:
            self.previous.clear()
            self.word.clear()
            return
        if 65 <= byte <= 90 or 97 <= byte <= 122 or (byte == 39 and self.word):
            self.word.append(byte)
        elif self.word:
            word = bytes(self.word).lower()
            self.word.clear()
            if len(self.previous) >= 2:
                self.follows.setdefault(tuple(self.previous[-2:]), set()).add(word[0])
            self.previous.append(word)


def director(folder, prompt, seed):
    r = json.loads((folder / "turns.json").read_text())
    if tuple(r["features"]) != FEATURES or len(r["weights"]) != len(FEATURES):
        raise ValueError("wrong turn model")
    return Director(prompt, torch.tensor(r["weights"]), seed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    fit(p.parse_args().folder)

"""Speaker labels are opaque local pointers. Histories stop before the next header."""

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from pure_f4_delta_ssm_v1_3.data import tiny_shakespeare_bytes

from ..architecture.corpus import SOURCES, source
from ..score import turns
from ..trust.plays import parse, shingles

WINDOW = 16
NEW = WINDOW
WIDTH = 24
WORD = re.compile(rb"[a-z]+(?:'[a-z]+)*")


def speeches(buf, complete=False):
    offsets = turns(buf)
    for j, (_, end, name) in enumerate(offsets):
        if j + 1 == len(offsets) and not complete:
            break
        stop = offsets[j + 1][0] if j + 1 < len(offsets) else len(buf)
        yield name, buf[end:stop].strip().lower()


def scenes(folder: Path, name):
    # First verify the pinned HTML and all anchor counts in the parent loader.
    body, _, meta = source(folder, name)
    raw = (folder / (name + ".html")).read_bytes()
    if name == "midsummer":
        raw = raw.replace(b"<A NAME=4.1.1>lying asleep.</A><br>", b"")
    return split_scenes(raw, body, meta["scenes"])


def split_scenes(raw, body, count):
    pieces = re.split(rb"(?i)(?=<h3>SCENE\b)", raw)[1:]
    blocks = [parse(part)[0] for part in pieces]
    if len(blocks) != count or b"".join(blocks) != body:
        raise ValueError("scene boundaries")
    return [list(speeches(buf, True)) for buf in blocks], body


def tokens(body):
    w = WORD.findall(body)
    return w if len(w) <= WIDTH else w[: WIDTH // 2] + w[-WIDTH // 2 :]


def encode_scene(scene, vocab):
    names = [name for name, _ in scene]
    idx = {key: i for i, key in enumerate(dict.fromkeys(names))}
    label = np.array([idx[key] for key in names])
    # Match terms directly from each already observed header. No roster lookup.
    stop = {b"the", b"and", b"of", b"first", b"second", b"third", b"all", b"both"}
    terms = [set(WORD.findall(n.lower())) - stop for n in idx]
    x = np.zeros((len(scene), WIDTH), np.int64)
    flags = np.zeros((len(scene), 4), np.float32)
    mentions = np.zeros((len(scene), len(idx)), np.float32)
    for i, (_, body) in enumerate(scene):
        ids = [vocab.get(w, 1) for w in tokens(body)]
        x[i, : len(ids)] = ids
        flags[i] = [
            np.log1p(len(body)) / 6,
            body.endswith(b"?"),
            body.endswith(b"!"),
            body.endswith(b":"),
        ]
        words = set(WORD.findall(body))
        mentions[i] = [bool(words & t) for t in terms]
    for end in range(WINDOW, len(scene)):
        sl = slice(end - WINDOW, end)
        local = label[sl]
        # Identify people by order of appearance in the 16 visible turns.
        roster = list(dict.fromkeys(local))
        slots = {key: i for i, key in enumerate(roster)}
        speakers = [slots[k] for k in local]
        hits = np.zeros((WINDOW, WINDOW + 1), np.float32)
        hits[:, : len(roster)] = mentions[sl][:, roster]
        answer = slots.get(label[end], NEW)
        yield (speakers, x[sl], flags[sl], hits, answer)


@dataclass
class Batch:
    speakers: torch.Tensor
    words: torch.Tensor
    prosody: torch.Tensor
    hits: torch.Tensor
    answer: torch.Tensor

    def subset(self, i):
        return Batch(*(t[i] for t in vars(self).values()))

    def inputs(self):
        return self.speakers, self.words, self.prosody, self.hits

    def hard(self):
        return (
            (self.speakers.amax(1) >= 2)
            & (self.answer != NEW)
            & (self.answer != self.speakers[:, -2])
        )


def dataset(groups, vocab, device):
    rows = []
    spans = []
    for scene in groups:
        start = len(rows)
        rows.extend(encode_scene(scene, vocab))
        if len(rows) > start:
            spans.append(len(rows) - start)
    return Batch(
        *(torch.as_tensor(np.array(t), device=device) for t in zip(*rows, strict=True))
    ), spans


def load(folder, device):
    train, sha = tiny_shakespeare_bytes("train", offline=True)
    text = bytes(train.tolist())
    group = list(speeches(text))
    freq = Counter(w for _, body in group for w in tokens(body))
    vocab = {
        w: j + 2 for j, w in enumerate(sorted(w for w, n in freq.items() if n >= 4))
    }
    training, _ = dataset([group], vocab, device)
    known = set(shingles(text))
    development = {}
    for name in SOURCES:
        blocks, buf = scenes(folder, name)
        if known.intersection(shingles(buf)):
            raise ValueError(name)
        development[name] = dataset(blocks, vocab, device)
    return training, development, vocab, sha

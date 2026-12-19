"""Synthetic records using literal training fragments. Gold paths never enter Bind."""

import re
from dataclasses import dataclass, replace

import numpy as np
import torch

VERBS = ("love", "tell", "give", "know", "leave", "bid")
VOCAB = ("i", "you", "thee", "me", *VERBS)
FORMS = ("i {} thee", "i {} you", "you {} me")


def lexicon(text):
    phrases = [[p.format(v) for p in FORMS] for v in VERBS]
    for row in phrases:
        for s in row:
            if not re.search(rb"\b" + s.encode() + rb"\b", text.lower()):
                raise ValueError(s)
    return np.array(
        [[[VOCAB.index(w) for w in s.split()] for s in row] for row in phrases]
    )


@dataclass
class Records:
    # Canonical fields used by the simulator only.
    source: np.ndarray
    target: np.ndarray
    verb: np.ndarray
    form: np.ndarray
    cast: int
    start: np.ndarray
    path: np.ndarray

    def surface(self, book):
        pair = np.stack([self.source, self.target], -1)
        names = np.where((self.form == 2)[..., None], pair[..., ::-1], pair)
        return names, book[self.verb, self.form]

    def inputs(self, book, device):
        def put(x):
            return torch.as_tensor(x, device=device, dtype=torch.long)

        names, words = self.surface(book)
        return put(names), put(words), self.cast, put(self.start), put(self.path)

    def truth(self):
        rows = np.arange(self.start.size)
        memory = np.full((rows.size, len(VERBS), self.cast + 1), self.cast)
        for s, v, t in zip(self.source.T, self.verb.T, self.target.T, strict=True):
            memory[rows, v, s] = t
        state = self.start
        trace = []
        for v in self.path.T:
            state = memory[rows, v, state]
            trace.append(state)
        return np.stack(trace, 1)

    def reverse(self):
        return replace(
            self,
            **{
                k: getattr(self, k)[:, ::-1].copy()
                for k in ("source", "target", "verb", "form")
            },
        )


def random_graph(rng, batch, cast, depth, withheld=False):
    # One random outgoing edge per address, extra writes, and 10% unfilled on average.
    count = cast * len(VERBS)
    keys = rng.random((batch, count)).argsort(1)[:, : count - count // 10]
    keys = np.concatenate([keys, keys[:, : count // 2]], axis=1)
    keys = np.take_along_axis(keys, rng.random(keys.shape).argsort(1), axis=1)
    src, verb = np.divmod(keys, len(VERBS))
    dst = (src + rng.integers(1, cast, size=keys.shape)) % cast
    form = rng.integers(3, size=keys.shape)
    # Withhold "i love you", "i tell you", but both verbs are seen in both directions.
    form = np.where((verb < 2) & (form == 1), 0, form)
    path = rng.integers(len(VERBS), size=(batch, depth))
    if withheld:
        if depth < 2:
            raise ValueError("need two steps")
        path[:, :2] = [0, 1]
        form = np.where((verb < 2) & (form == 0), 1, form)
    else:
        for j in range(1, depth):
            mask = (path[:, j - 1] == 0) & (path[:, j] == 1)
            path[mask, j] = 2
    return Records(src, dst, verb, form, cast, rng.integers(cast, size=batch), path)


def forks(rng, batch, depth, cut):
    """Two disjoint chains, obsolete edges, shuffled valid edges and an identical tail."""
    cast = 2 * (depth + 1) + 3
    ids = rng.random((batch, cast)).argsort(1)
    nodes = ids[:, :-3].reshape(batch, depth + 1, 2)
    path = rng.integers(len(VERBS), size=(batch, depth))
    src = nodes[:, :-1].reshape(batch, -1)
    dst = nodes[:, 1:].reshape(batch, -1)
    verb = path.repeat(2, axis=1)
    form = rng.integers(3, size=path.shape).repeat(2, axis=1)
    order = rng.random(src.shape).argsort(1)
    old_order = rng.random(src.shape).argsort(1)

    def assemble(old, final, last):
        return np.column_stack(
            [
                np.take_along_axis(old, old_order, 1),
                np.take_along_axis(final, order, 1),
                last,
            ]
        )

    def targets(x):
        return assemble(np.broadcast_to(ids[:, -1:], dst.shape), x, ids[:, -2])

    a = Records(
        assemble(src, src, ids[:, -3]),
        targets(dst),
        assemble(verb, verb, rng.integers(len(VERBS), size=batch)),
        assemble(rng.integers(3, size=form.shape), form, rng.integers(3, size=batch)),
        cast,
        nodes[:, 0, 0],
        path,
    )
    swapped = dst.copy()
    left = cut * 2
    swapped[:, left : left + 2] = dst[:, left : left + 2][:, ::-1]
    b = replace(a, target=targets(swapped))
    irrelevant = replace(a, target=a.target.copy())
    irrelevant.target[:, -1] = ids[:, -1]
    restated = replace(a, form=np.where(a.form == 2, 0, 2))
    return a, b, irrelevant, restated

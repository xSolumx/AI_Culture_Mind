"""Hidden worlds. Only the evaluator and episode generator know the true rules."""

from __future__ import annotations

import numpy as np
import torch

from compare_recurrences import GROUPS

# Each alphabet generates the world. Ordering is secretly permuted in each run.
SYMBOLS = {"q8": (1, 2, 5, 6), "d4": (1, 3, 4, 5), "s3": (1, 2, 3, 4)}
ALPHABET = 4


def law(name, seed):
    rng = np.random.default_rng(seed)
    return GROUPS[name].table[:, rng.permutation(SYMBOLS[name])]


def endpoints(transitions, words):
    """Independent left-to-right reference. Last column is implicit padding."""
    table = np.column_stack([transitions, np.arange(len(transitions))])
    state = np.zeros(words.shape[:-1], dtype=np.int64)
    for token in np.moveaxis(words, -1, 0):
        state = table[state, token]
    return state


def episodes(transitions, seed, steps, batch, writes=5):
    # The model sees keys and values in write order, then one key and one answer.
    rng = np.random.default_rng(seed)
    shape = (steps, batch, writes + 1)
    words = rng.integers(ALPHABET, size=(*shape, 4), dtype=np.int64)
    lengths = rng.integers(1, 5, size=(*shape, 1))
    words[np.arange(4) >= lengths] = ALPHABET
    states = endpoints(transitions, words)
    values = rng.integers(4, size=(*shape[:2], writes), dtype=np.int64)
    answer = np.full(shape[:2], -1, dtype=np.int64)
    for i in range(writes):
        answer = np.where(states[..., i] == states[..., -1], values[..., i], answer)
    return tuple(torch.from_numpy(x) for x in (words, values, answer))

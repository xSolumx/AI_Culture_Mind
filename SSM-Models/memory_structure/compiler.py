"""Infer endpoint classes from a learned similarity predicate, without cardinality."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import torch
from latent_group_discovery import TransitionEvidence
from pure_f4_delta_ssm_v1_3.dynamic_keys import KeyState, discover


@dataclass(frozen=True)
class Program:
    transitions: np.ndarray
    table: np.ndarray
    support: np.ndarray

    def keys(self, words):
        """Exactly compose integer actions. Start at the empty word."""
        state = np.zeros(words.shape[:-1], dtype=np.int64)
        for token in np.moveaxis(words, -1, 0):
            state = self.transitions[state, token]
        return state


def vocabulary(alphabet, depth):
    words = [
        w
        for n in range(depth + 1)
        for w in itertools.product(range(alphabet), repeat=n)
    ]
    return torch.tensor([w + (alphabet,) * (depth - len(w)) for w in words])


def close(relation, alphabet):
    """Require an equivalence relation, deterministic extensions and regular closure."""
    if relation.ndim != 2 or relation.shape[0] != relation.shape[1] or alphabet < 2:
        raise ValueError("invalid relation dimensions")
    if not np.all(relation.diagonal()) or not np.array_equal(relation, relation.T):
        raise ValueError("relation is not reflexive and symmetric")
    # Two words must have identical neighborhoods iff they match.
    _, labels = np.unique(relation, axis=0, return_inverse=True)
    labels = labels.ravel()
    if not np.array_equal(relation, labels[:, None] == labels):
        raise ValueError("nontransitive learned equality")
    count = int(labels.max()) + 1
    if not 2 <= count <= 255:
        raise ValueError("trivial or oversized endpoint partition")
    evidence = TransitionEvidence(count, alphabet)
    # Shortlex enumeration places every one-token extension at 1 + a*i + t.
    for i in range(1, len(labels)):
        parent, token = divmod(i - 1, alphabet)
        state = labels[parent]
        if evidence.next_states[state, token] not in (-1, labels[i]):
            raise ValueError("inconsistent endpoint extensions")
        evidence.next_states[state, token] = labels[i]
        evidence.counts[state, token] += 1
    if evidence.counts.min() < 2:
        raise ValueError("insufficient endpoint extension coverage")
    recovered = evidence.recover(base_state=int(labels[0]))
    table = recovered.group.table
    return Program(
        table[:, recovered.input_elements],
        table,
        evidence.counts[recovered.element_to_state],
    )


@torch.no_grad()
def comparisons(model):
    alphabet = len(model.angles)
    words = vocabulary(alphabet, 4).to(model.angles.device)
    states = model.encode(words)
    relation = model.logits(states @ states.T) >= 0
    return relation.cpu().numpy()


def agreement(relation):
    """Majority by overlap of the learned sets of synonyms (Sørensen–Dice)."""
    x = relation.astype(np.float64)
    mass = x.sum(1)
    return 4 * (x @ x.T) > mass[:, None] + mass[None, :]


def compile_model(model):
    return close(agreement(comparisons(model)), len(model.angles))


def lookup(names, keys, values):
    """Exact dynamic lookup over delimited, variable-width names and learned IDs.

    Names are left padded with -1. Every record has one delimiter, one width,
    four name bytes, one address and (except for the query) one payload byte.
    255 occurs only at record starts. No partial key can be accepted.
    """
    if names.ndim != 3 or names.size(-1) != 4 or names.shape[:2] != keys.shape:
        raise ValueError("expected [batch, writes + query, 4] names and one key each")
    if values.shape != (len(names), keys.size(1) - 1):
        raise ValueError("expected one value per write")
    mask = names != -1
    if (
        not mask[..., -1].all()
        or (mask[..., :-1] & ~mask[..., 1:]).any()
        or (names < -1).any()
        or (names >= 255).any()
        or (values < 0).any()
        or (values >= 255).any()
        or (keys < 0).any()
        or (keys >= 255).any()
    ):
        raise ValueError("invalid name or reserved byte")
    widths = mask.long().sum(-1, keepdim=True)
    key = torch.cat(
        [torch.full_like(widths, 255), widths, names.clamp_min(0), keys[..., None]], -1
    )
    records = torch.cat([key[:, :-1], values[..., None]], -1).flatten(1)
    # Decode once with the original bounded-history suffix matcher.
    stream = torch.cat([records, key[:, -1]], -1)
    if stream.size(1) > 4096:
        raise ValueError("stream exceeds the history budget")
    match, _ = discover(stream[:, -1:], KeyState(stream[:, :-1].byte()), order=7)
    return torch.where(match.length[:, -1] == 7, match.value[:, -1], -1)

"""Infer a finite address partition from continuous actions alone, without a cutoff."""

from __future__ import annotations

import numpy as np
import torch

from .compiler import close, vocabulary


def feasible(scores, alphabet):
    """Enumerate all valid partitions realizable by thresholding similarity.

    Every equivalence relation is a disjoint union of cliques. In decreasing
    score order, connected components can only merge. A maximum spanning tree
    records every score at which two components merge. Only the resulting
    partitions can possibly be valid. Reject any with missing within-class
    edges at the last merge, or with an invalid extension table.
    """
    n = len(scores)
    if (
        scores.shape != (n, n)
        or not np.isfinite(scores).all()
        or not np.array_equal(scores, scores.T)
    ):
        raise ValueError("expected a finite symmetric matrix")
    active = np.zeros(n, dtype=bool)
    active[0] = True
    best = scores[0].astype(float).copy()
    parent = np.zeros(n, dtype=int)
    edges = []
    for _ in range(n - 1):
        best[active] = -np.inf
        j = int(best.argmax())
        edges.append((best[j], parent[j], j))
        active[j] = True
        update = ~active & (scores[j] > best)
        best[update] = scores[j, update]
        parent[update] = j
    edges.sort(reverse=True)
    labels = np.arange(n)
    solutions = []
    for i, (score, a, b) in enumerate(edges):
        labels[labels == labels[b]] = labels[a]
        count = n - i - 1
        if count < 2:
            break
        if score == edges[i + 1][0] or count > (n - 1) // (2 * alphabet):
            continue
        # A separating level must include the weakest within-class edge
        # before including any between-class edge. The weakest edge can
        # be weaker than the last tree edge. Check the whole interval.
        same = labels[:, None] == labels
        low = float(edges[i + 1][0])
        high = float(scores[same].min())
        if high <= low:
            continue
        try:
            program = close(same, alphabet)
        except ValueError:
            continue
        solutions.append((low, high, program))
    return solutions


@torch.no_grad()
def infer(model):
    """Consume only the angles, never the trained cutoff, logits or overlaps."""
    words = vocabulary(len(model.angles), 4).to(model.angles.device)
    x = model.encode(words)
    scores = (x @ x.T).cpu().numpy()
    return feasible((scores + scores.T) / 2, len(model.angles))

"""Boundary, causal, pairing, control and recurrent state checks."""

import numpy as np
import pytest
import torch

from ...model import RecurrentLM
from ..plan.model import WINDOW, Planner
from .corpus import nonoverlap
from .evaluate import compact, flip, label_masks, perturb
from .intervene import inside_word, split_at
from .lexical import delta, segment
from .read import Read
from .state import Conditioning, cache, decode
from .verify import bootstrap, credit, validate


def test_control_does_not_leak_dialogue_and_mean_is_exact():
    torch.manual_seed(4)
    net = Planner().eval()
    with torch.no_grad():
        net.out.weight.normal_()
    z = torch.randn(5, 4, 69)
    h = torch.randn(1, 12, 192)
    p = net(z, 3)
    actual = net.residual(h, p.mean(0, keepdim=True))
    torch.testing.assert_close(
        actual, net.residual(h, p).mean(0, keepdim=True), rtol=1e-5, atol=1e-5
    )
    empty = net(torch.zeros_like(z), 3)
    torch.testing.assert_close(empty, empty[:1].expand_as(empty))
    changes = perturb(z)
    torch.testing.assert_close(changes["reverse"][:, 0], z[:, 2])
    torch.testing.assert_close(changes["reverse"][:, -1], z[:, -1])
    assert not changes["last"][:, :-1].any()
    assert not changes["meta"][:, :, :64].any()
    torch.testing.assert_close(changes["meta"][:, :, 64:], z[:, :, 64:])


@torch.no_grad()
def test_no_future_or_masked_memory():
    torch.manual_seed(25)
    model = Read().eval()
    model.out.weight.normal_()
    h = torch.randn(2, 10, 192)
    k = torch.randn(2, 511, 192)
    v = torch.randint(256, (2, 511))
    full = model(h, k, v, adaptive=True)
    torch.testing.assert_close(
        full[:, :5], model(h[:, :5], k, v, adaptive=True), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        full[:, :1], model(h, k, v, adaptive=False)[:, :1], atol=1e-5, rtol=1e-5
    )
    mask = torch.zeros_like(v, dtype=torch.bool)
    masked = model(h, k, v, adaptive=True, mask=mask)
    assert torch.isfinite(masked).all()
    torch.testing.assert_close(masked, model(h, -k, 255 - v, adaptive=True, mask=mask))
    assert not torch.allclose(masked, full)


def test_state_equivalence_gradient_and_causality():
    torch.manual_seed(74)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = RecurrentLM().to(device).requires_grad_(False).eval()
    ids = torch.randint(0, 256, (2, WINDOW + 140), device=device)
    z = torch.randn(2, 64, device=device)
    init = Conditioning(True).to(device)
    hist = cache(model, ids)
    res = decode(model, hist, init(z))
    torch.testing.assert_close(
        res, model(ids)["logits"][:, WINDOW - 1 :], atol=1e-4, rtol=1e-5
    )
    model.second.train()
    decode(model, hist, init(z)).square().mean().backward()
    assert init.proj.weight.grad.norm() > 0 and all(
        p.grad is None for p in model.parameters()
    )
    model.eval()
    with torch.no_grad():
        init.proj.weight.normal_(0, 0.01)
        changed = decode(model, hist, init(z))
        assert not torch.allclose(changed, res)
        torch.testing.assert_close(
            changed[:, :4],
            decode(model, cache(model, ids[:, : WINDOW + 3]), init(z)),
            atol=1e-4,
            rtol=1e-5,
        )


def test_pairing_masks_and_lexical_ties():
    assert compact(torch.tensor([2.0, 1.0, 3.0, 5.0])) == [[2.5, 1.0]]
    assert flip(torch.arange(4)).tolist() == [1, 0, 3, 2]
    with pytest.raises(ValueError):
        flip(torch.ones(1))
    group = [(512, 64, 1152, 12)]
    assert nonoverlap(group, {512: b"x" * 128}) == group
    assert not nonoverlap(group, {512: b"x" * 129})
    tokens = torch.tensor([list(b" " * 512 + b"Aa, I.")])
    masks = label_masks(tokens, torch.ones(1, 6, dtype=torch.bool))
    assert [int(m.sum()) for m in masks.values()] == [2, 1, 3]
    assert inside_word(tokens[:, 511:-1]).tolist() == [
        [False, True, True, False, False, True]
    ]
    assert delta({1}, {2}, {1}, {2}) == 2
    assert credit(np.array([-1, 0, 1])).tolist() == [0, 0.5, 1]


def test_boundary_through_blank_line():
    label, end = b"\nSALANIO:\n", b"\n\nNEXT:\n"
    body = b"A" * (WINDOW - len(label) - len(end))
    prefix = label + body + end
    assert split_at(prefix) == 0 and segment(prefix).strip() == body
    p = b"OLD:\nGo.\n\nFIRST:\nNo.\n\nNEXT:\n"
    p = p.replace(b"Go.", b"B" * (WINDOW - len(p) + 3))
    assert p[split_at(p) + 1 :].startswith(b"FIRST:") and segment(p).strip() == b"No."


def test_paired_bootstrap():
    x = np.arange(18).reshape(6, 3)
    mid, lo, hi = bootstrap(
        {"a": {"x": x, "y": x - 1}, "b": {"x": x, "y": x - 1}}, [("x", "y")], draws=108
    )
    for row in (mid, lo, hi):
        np.testing.assert_array_equal(row, np.ones((1, 3)))


def test_evidence():
    validate()

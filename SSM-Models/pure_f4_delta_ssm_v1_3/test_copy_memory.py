import pytest
import torch

from .copy_memory import ByteCopyHead, diagonal_prefix


@pytest.mark.parametrize("length", [1, 2, 3, 8, 31, 64])
def test_affine_copy_prefix_and_gradients(length):
    torch.manual_seed(length)
    a = torch.rand(2, length, 4, 1, dtype=torch.double)
    a[:, 2::5] = 0
    a[:, 1::4] = 1
    a.requires_grad_()
    u = torch.randn(2, length, 4, 27, requires_grad=True, dtype=torch.double)
    state = torch.randn_like(u[:, 0])
    decay, bias = diagonal_prefix(a, u)
    actual = decay * state[:, None] + bias
    expected = []
    for t in range(length):
        state = a[:, t] * state + u[:, t]
        expected.append(state)
    expected = torch.stack(expected, dim=1)
    torch.testing.assert_close(actual, expected)
    for x, y in zip(torch.autograd.grad(actual.square().sum(), (a, u)),
                    torch.autograd.grad(expected.square().sum(), (a, u)), strict=True):
        torch.testing.assert_close(x, y)


@torch.no_grad()
def test_copy_storage_causality_and_streaming():
    model = ByteCopyHead().eval()
    model.routing.weight[:, -2:].uniform_(-1, 1)
    x = torch.randint(256, (2, 65))
    whole = model(x)
    cache, parts = None, []
    for part in x.split([1, 13, 35, 15, 1], dim=1):
        result = model(part, cache)
        cache = result["states"]
        parts.append(result["logits"])
    torch.testing.assert_close(whole["logits"], torch.cat(parts, dim=1), atol=2e-5, rtol=1e-5)
    assert whole["logits"][:, 0].eq(0).all()
    state = whole["states"][0]
    assert torch.equal(state.memory, cache[0].memory)
    assert torch.equal(state.previous, x[:, -1:])
    for tensor in (state.memory, state.previous):
        assert tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()

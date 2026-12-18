import pytest
import torch

from .copy_memory import ByteCopyHead, diagonal_prefix
from .compact_delta import compact
from .benchmark_train import TrainingConfig, _build_model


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


@pytest.mark.parametrize("arm", ["copy_delta", "pointer_delta"])
def test_joint_logits_stream_and_hard_gradient(arm):
    cfg = TrainingConfig(update_rank=1, memory_width=8, readout_mode="vector", channel_mixer="swiglu")
    model = _build_model(arm, cfg)
    x = torch.randint(256, (2, 19))
    with torch.no_grad():
        model.copy_head.routing.weight[:, -2:].fill_(0.4)
    whole = model(x)
    if arm == "pointer_delta":
        torch.testing.assert_close(whole["logits"].exp().sum(-1), torch.ones_like(x, dtype=torch.float))
    whole["logits"].square().mean().backward()
    for p in model.parameters():
        assert p.grad is not None and p.grad.isfinite().all()
    model.eval()
    with torch.no_grad():
        first = model(x[:, :9])
        last = model(x[:, 9:], first["states"])
        torch.testing.assert_close(last["logits"], whole["logits"][:, 9:], atol=2e-5, rtol=1e-5)
        assert model.cache_scalars == 2 * (8 * 27 + 3 * 32) + 109


def test_compact_control_drops_only_inactive_parameters():
    cfg = TrainingConfig(memory_width=8, channel_mixer="swiglu", readout_mode="vector")
    with pytest.raises(ValueError, match="working-only"):
        compact(_build_model("protected_delta", cfg))
    original = _build_model("working_delta", cfg).eval()
    model = compact(original)
    assert model.config.update_rank == 1 and model.config.memory_width == 4
    x = torch.randint(256, (2, 15))
    torch.testing.assert_close(model(x)["logits"], original(x)["logits"])

from dataclasses import replace
import sys

import pytest
import torch

from .benchmark_train import TrainingConfig, _build_model
from .model import ExceptionalDeltaConfig, ExceptionalDeltaLM, ExceptionalDeltaState
from .protected import previous_valid
from .protected_recall import examples, passed


def test_task_requires_last_matching_key_and_balances_query_types():
    x, y, changed = examples(100, 64, torch.Generator().manual_seed(2819))
    assert changed.sum() == 50
    for tokens, label, overwrite in zip(x, y, changed, strict=True):
        keys = tokens[:-1].le(2).nonzero().flatten()
        assert keys.numel() == 3 and keys[-1] < 24
        assert tokens[keys[:2]].unique().numel() == 2
        assert tokens[keys + 1].unique().numel() == 3
        matches = keys[tokens[keys] == tokens[-1]]
        assert matches.numel() == 1 + int(overwrite)
        assert tokens[matches[-1] + 1] == label
    stats = dict(overwrite=1.0, untouched=0.95, wiped_overwrite=0.125, wiped_untouched=0.125)
    assert passed({"scores": {"4096": stats}})
    assert not passed({"scores": {"4096": {**stats, "untouched": 0.89}}})
    assert not passed({"scores": {"4096": {**stats, "wiped_overwrite": 0.76}}})


def tiny(**kwargs):
    torch.manual_seed(7401)
    config = ExceptionalDeltaConfig(
        d_model=32, num_layers=1, action_geometry="canonical_product",
        primitive_transport_enabled=False, protected_slots=4, readout_mode="vector",
        channel_mixer="swiglu", **kwargs,
    )
    return ExceptionalDeltaLM(config)


def test_binding_contract():
    config = tiny().config
    for change in (dict(d_conv=1), dict(primitive_transport_enabled=True),
                   dict(update_rank=3), dict(protected_slots=8),
                   dict(primitive_decay_only=True), dict(local_mixer="none")):
        with pytest.raises(ValueError, match="protected"):
            replace(config, **change)
    kwargs = dict(d_model=32, layers=2, memory_width=8, channel_mixer="swiglu", readout_mode="vector")
    for arm in ("protected_delta", "working_delta"):
        model = _build_model(arm, TrainingConfig(**kwargs))
        assert model.cache_scalars == 2 * (8 * 27 + 3 * 32)
        assert model.blocks[0].action_controller is None


def test_compact_local_delta_stream_and_gradients():
    torch.manual_seed(2819)
    model = _build_model("local_delta", TrainingConfig(
        update_rank=1, memory_width=8, readout_mode="vector", channel_mixer="swiglu"
    ))
    assert not any("binding" in name or "action_controller" in name
                   for name, _ in model.named_parameters())
    x = torch.randint(256, (2, 32))
    out = model(x)
    out["logits"].square().mean().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0, name
    with torch.no_grad():
        first = model(x[:, :11])
        last = model(x[:, 11:], first["states"])
        torch.testing.assert_close(out["logits"][:, 11:], last["logits"])
        for state in last["states"]:
            assert state.memory.abs().amax(dim=-1).gt(0).all()


def test_previous_valid_respects_padding_and_cache():
    x = torch.arange(10).reshape(2, 5, 1)
    valid = torch.tensor([[0, 1, 0, 1, 1], [0, 0, 1, 0, 0]], dtype=torch.bool)
    prior = previous_valid(x, torch.full((2, 1, 2), 99), valid)
    assert prior.squeeze(-1).tolist() == [[99, 99, 1, 1, 3], [99, 99, 99, 7, 7]]


def test_no_op_overwrite_and_gradient_isolation():
    model = tiny(primitive_backend="reference")
    block = model.blocks[0]
    gate = block.binding.admission
    tokens = torch.tensor([[31, 14, 31, 23]])
    with torch.no_grad():
        gate.weight.zero_()
        gate.bias.fill_(1)
        features = block.input_projection(block.norm(model.embedding(tokens))).chunk(2, -1)[0]
        slot = block.binding.address(features[0, 0]).argmax().item() + 4
        payloads = block.binding.payload(features)
    initial = torch.randn(1, 8, 27, requires_grad=True)
    state = ExceptionalDeltaState(initial, torch.zeros(1, 32, 3))
    first = model(tokens[:, :1], [state])["states"][0]
    assert torch.equal(first.memory[:, 4:], initial[:, 4:])
    second = model(tokens[:, 1:2], [first])["states"][0]
    torch.testing.assert_close(second.memory[0, slot], payloads[0, 1])
    others = [i for i in range(4, 8) if i != slot]
    assert torch.equal(second.memory[:, others], initial[:, others])
    grad = torch.autograd.grad(second.memory[:, 4:].sum(), initial)[0]
    assert grad[:, slot].eq(0).all() and grad[:, others].eq(1).all()
    with torch.no_grad():
        gate.bias.fill_(-1)
        held = model(tokens[:, 2:3], [second])["states"][0]
        assert torch.equal(held.memory[:, 4:], second.memory[:, 4:])
        gate.bias.fill_(1)
        final = model(tokens[:, 3:], [held])["states"][0]
        torch.testing.assert_close(final.memory[0, slot], payloads[0, 3])
        assert torch.equal(final.memory[:, others], initial[:, others])


def test_stream_masks_and_chunked_gradient():
    model = tiny(primitive_sequence_backend="chunked_parallel")
    tokens = torch.randint(256, (2, 64))
    mask = torch.rand_like(tokens, dtype=torch.float) > 0.25
    result = model(tokens, valid_mask=mask)
    result["logits"].square().mean().backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
        if "binding." in name:
            assert param.grad.abs().max() > 0, name
    with torch.no_grad():
        for i in range(2):
            x = tokens[i, mask[i]].unsqueeze(0)
            prefix = model(x[:, :9])
            suffix = model(x[:, 9:], prefix["states"])
            actual = torch.cat((prefix["logits"], suffix["logits"]), dim=1)
            torch.testing.assert_close(actual[0], result["logits"][i, mask[i]], atol=2e-6, rtol=2e-5)
            torch.testing.assert_close(suffix["states"][0].memory[0], result["states"][0].memory[i])


@pytest.mark.skipif(sys.platform != "linux" or not torch.cuda.is_available()
                    or torch.cuda.get_device_capability() != (7, 5), reason="SM75 only")
def test_native_binding_gradients_and_long_hold():
    native = tiny(primitive_backend="cuda", primitive_sequence_backend="recurrent").cuda()
    ref = tiny(primitive_backend="reference", primitive_sequence_backend="recurrent").cuda()
    tokens = torch.randint(256, (3, 37), device="cuda")
    outputs = []
    for model in (native, ref):
        out = model(tokens)
        outputs.append(out["logits"])
        (out["logits"].square().mean() + out["states"][0].memory.square().mean()).backward()
    torch.testing.assert_close(*outputs)
    for p, q in zip(native.parameters(), ref.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, atol=2e-6, rtol=2e-4)
    with torch.no_grad():
        block = native.blocks[0]
        block.binding.admission.weight.zero_()
        block.binding.admission.bias.fill_(-1)
        initial = torch.randn(1, 8, 27, device="cuda")
        state = ExceptionalDeltaState(initial, initial.new_zeros(1, 32, 3))
        final = native(tokens[:1, :1].expand(1, 4096), [state])["states"][0]
        assert torch.equal(initial[:, 4:], final.memory[:, 4:])

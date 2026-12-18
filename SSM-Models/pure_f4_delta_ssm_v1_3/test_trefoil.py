import pytest
import torch

from .trefoil import Config, Trefoil, objective


def tiny(predictive=False):
    torch.manual_seed(7)
    return Trefoil(Config(width=32, heads=4, kv_heads=2, hidden=48, window=8, predictive=predictive))


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_streaming_exits_are_causal(depth):
    model = tiny().eval()
    x = torch.randint(256, (2, 37))
    with torch.inference_mode():
        full = model(x, all_exits=True)["exits"][depth-1]
        out = model(x[:, :12], passes=depth, cache=True)
        torch.testing.assert_close(out["logits"], full[:, :12])
        cache = out["state"]
        assert len(cache[0]) == depth
        logits = torch.cat([model.step(t, cache) for t in x[:, 12:].split(1, 1)], 1)
        torch.testing.assert_close(logits, full[:, 12:], rtol=2e-5, atol=2e-6)


def test_auxiliary_targets_never_enter_forward():
    model = tiny(True)
    x = torch.randint(256, (3, 23))
    out = model(x[:, :-1], all_exits=True)
    assert not out["latent"].requires_grad
    torch.testing.assert_close(out["logits"], model(x[:, :-1])["logits"])
    objective(out, x[:, 1:], model).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert model.phase.grad.abs().sum((1, 2)).gt(0).all()


def test_bad_geometry_and_invalid_depth():
    with pytest.raises(ValueError):
        Config(kv_heads=4)
    with pytest.raises(ValueError):
        tiny()(torch.ones(1, 4, dtype=torch.long), passes=4)


@pytest.mark.parametrize("depth", [2, 3])
def test_independent_blocks_have_their_own_cache_and_gradients(depth):
    model = Trefoil(Config(width=32, heads=4, kv_heads=2, hidden=48, window=8,
                           passes=depth, independent=True, predictive=True))
    x = torch.randint(256, (2, 23))
    result = model(x[:, :-1], all_exits=True)
    objective(result, x[:, 1:], model).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert len({m.qkv.weight.data_ptr() for m in (model, *model.extra)}) == depth
    with torch.inference_mode():
        state = model(x[:, :8], cache=True)["state"]
        y = torch.cat([model.step(t, state) for t in x[:, 8:-1].split(1, 1)], 1)
        torch.testing.assert_close(y, result["logits"][:, 8:], rtol=2e-5, atol=2e-6)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5),
                    reason="requires native SM75")
@pytest.mark.parametrize("arm,depth", [("independent", 3), ("future", 2), ("student", 2)])
@torch.inference_mode()
def test_graph_with_unaligned_prefix_and_multiple_ring_wraps(arm, depth):
    from .trefoil_decode import Decoder
    from .trefoil_train import make
    torch.manual_seed(11)
    model = make(arm).cuda().eval()
    ids = torch.randint(256, (1, 513), device="cuda")
    reference = model(ids, passes=depth)["logits"]
    decoder = Decoder(model, ids[:, :149], passes=depth, fused=True)
    torch.testing.assert_close(decoder.initial, reference[:, 148:149], atol=2e-5, rtol=2e-5)
    outputs = [decoder.step(x).clone() for x in ids[:, 149:].split(1, 1)]
    torch.testing.assert_close(torch.cat(outputs, 1), reference[:, 149:], atol=2e-5, rtol=2e-5)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5),
                    reason="requires native SM75")
@pytest.mark.parametrize("length", [160, 4140])
@torch.inference_mode()
def test_copy_step_tracks_exact_suffix_search(length):
    from .dynamic_keys import discover, SuffixPolicy
    from .trefoil_copy import CopyStep
    torch.manual_seed(21)
    policy = SuffixPolicy().eval().cuda()
    ids = torch.randint(0, 4, (1, length), device="cuda")
    ids[:, -12:] = 76
    z = torch.randn(1, length, 256, device="cuda")
    full = policy(z, discover(ids, alternatives=True)[0])
    step = CopyStep(policy, ids[:, :-32])
    outputs = [step(ids[:, i:i+1], z[:, i:i+1]) for i in range(length-32, length)]
    torch.testing.assert_close(torch.cat(outputs, 1), full[:, -32:], atol=2e-5, rtol=2e-5)

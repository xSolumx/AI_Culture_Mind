import pytest
import torch

from .dynamic_keys import CopyPolicy, DynamicDeltaLM, KeyState, discover
from .model import ExceptionalDeltaConfig, ExceptionalDeltaLM


def oracle(row, t, window, order):
    for n in range(min(order, t + 1), 0, -1):
        found = [p for p in range(max(t - window, n - 1), t)
                 if row[p - n + 1:p + 1] == row[t - n + 1:t + 1]]
        if found:
            return [row[found[-1] + 1], n, t - found[-1], min(2, len(found))]
    return [0, 0, 0, 0]


@pytest.mark.parametrize("order,window", [(1, 1), (2, 3), (6, 8), (6, 4096)])
def test_discovery_matches_strictly_causal_oracle_and_stream(order, window):
    torch.manual_seed(45)
    x = torch.randint(4, (4, 53))
    x[0, :13] = 0
    x[1, 5:16] = 255
    x[2, 37:43] = x[2, 6:12]
    expected = torch.tensor([[oracle(row, t, window, order) for t in range(len(row))]
                             for row in x.tolist()])
    for chunks in ([53], [1, 3, 15, 25, 8, 1]):
        cache, pieces = None, []
        for part in x.split(chunks, dim=1):
            match, cache = discover(part, cache, order=order, window=window)
            pieces.append(torch.stack(list(vars(match).values())[:4], -1))
            assert cache.history.untyped_storage().nbytes() <= len(x) * (window + order - 1)
        assert torch.equal(torch.cat(pieces, 1), expected)


def test_copy_is_normalized_and_identity_invariant():
    torch.manual_seed(7)
    x = torch.randint(6, (3, 56))
    perm = torch.randperm(256)
    logits = torch.randn(3, 56, 256)
    policy = CopyPolicy()
    result = policy(logits, discover(x)[0])
    permuted = policy(logits[..., perm.argsort()], discover(perm[x])[0])
    torch.testing.assert_close(permuted[..., perm], result)
    torch.testing.assert_close(result.exp().sum(-1), torch.ones_like(x).float())
    torch.testing.assert_close(result[:, 0], logits[:, 0].log_softmax(-1))
    result.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in policy.parameters())


def test_compact_integration_streams_without_future_context():
    cfg = ExceptionalDeltaConfig(d_model=24, num_layers=1, memory_width=4, update_rank=1,
                                 primitive_transport_enabled=False, action_geometry="canonical_product",
                                 local_delta=True, channel_mixer="swiglu", readout_mode="vector")
    model = DynamicDeltaLM(ExceptionalDeltaLM(cfg), window=8).eval()
    x = torch.randint(6, (2, 23))
    with torch.inference_mode():
        full = model(x)
        states, logits = None, []
        for chunk in x.split([6, 1, 9, 7], dim=1):
            result = model(chunk, states)
            states = result["states"]
            logits.append(result["logits"])
        assert isinstance(states[-1], KeyState)
        torch.testing.assert_close(full["logits"], torch.cat(logits, dim=1))
        with pytest.raises(ValueError):
            model(x, states[:-1])

import pytest
import torch

from .dynamic_keys import CopyPolicy, DynamicDeltaLM, KeyState, discover
from .model import ExceptionalDeltaConfig, ExceptionalDeltaLM
from .dynamic_eval import episodes
from .dynamic_confirm import overlap, test_samples as disjoint_samples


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


@pytest.mark.parametrize("window", [1, 4, 17, 4096])
def test_decode_matches_all_six_candidate_orders(window):
    torch.manual_seed(36)
    x = torch.randint(4, (4, 60))
    x[0, :] = 255
    x[1, 8:15] = 0
    full, _ = discover(x, window=window, alternatives=True)
    cache = None
    for index, token in enumerate(x.split(1, 1)):
        result, cache = discover(token, cache, window=window, alternatives=True)
        for name, expected in vars(full).items():
            assert torch.equal(getattr(result, name), expected[:, index:index + 1])
        for b, row in enumerate(x.tolist()):
            for n in range(1, 7):
                times = [p for p in range(max(index - window, n - 1), index)
                         if row[p - n + 1:p + 1] == row[index - n + 1:index + 1]]
                expected = [row[times[-1] + 1], index - times[-1], min(3, len(times))] if times else [0]*3
                assert result.alternatives[b, 0, n - 1].tolist() == expected


def test_dynamic_task_and_held_out_segments():
    stream = torch.arange(1001)
    samples = disjoint_samples(stream)
    assert torch.equal(torch.cat([y.flatten() for _, y in samples]), stream[1:897])
    for width in (1, 2):
        for live in (2, 4, 8):
            gen = torch.Generator().manual_seed(2903)
            train = episodes(gen, 64, live, width, unseen=False)
            x, y, changed = episodes(gen, 128, live, width, unseen=True)
            assert not set(y.tolist()).intersection(train[1].tolist())
            assert not set(x[:, -width:].flatten().tolist()).intersection(
                train[0][:, -width:].flatten().tolist())
            assert changed.sum() == len(x) // 2
            match = discover(x, alternatives=True)[0]
            assert torch.equal(match.alternatives[:, -1, width - 1, 0], y)
    x, y, _ = overlap(2903, 3, 64, batch=4)
    assert torch.equal(discover(x, alternatives=True)[0].alternatives[:, -1, 2, 0], y)


def test_length_selection_probability_and_gradients():
    cfg = ExceptionalDeltaConfig(d_model=16, num_layers=1)
    model = DynamicDeltaLM(ExceptionalDeltaLM(cfg), select_length=True)
    x = torch.randint(3, (2, 15))
    result = model(x)
    lp = result["logits"]
    torch.testing.assert_close(lp.logsumexp(-1), torch.zeros_like(lp[..., 0]))
    lp.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.policy.parameters())

"""Causality, locked masks, dropout, gradients and cached replay on SM75."""

import pytest
import torch

from .model import RecurrentLM, locked


def test_locked_mask():
    x = torch.ones(3, 64, 192)
    y = locked(x, 0.5, True)
    assert torch.equal(y, y[:, :1].expand_as(y))
    assert 0 < y.count_nonzero() < y.numel()
    assert torch.equal(x, locked(x, 0.5, False))


@pytest.mark.parametrize("attention", [True, False])
def test_prefix_and_training(attention):
    torch.manual_seed(16)
    model = RecurrentLM(attention=attention)
    ids = torch.randint(256, (2, 279))
    model(ids)["logits"].square().mean().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )
    model.eval()
    with torch.no_grad():
        z = model(ids)["logits"]
        for t in (1, 95, 128, 132):
            torch.testing.assert_close(
                model(ids[:, :t])["logits"], z[:, :t], atol=3e-5, rtol=2e-5
            )
    if attention:
        assert sum(p.numel() for p in model.parameters()) == 856512


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5),
    reason="SM75",
)
@torch.inference_mode()
def test_stream():
    from .decode import Stream

    torch.manual_seed(18)
    m = RecurrentLM().cuda().eval()
    ids = torch.randint(256, (1, 466), device="cuda")
    stream = Stream(m, ids[:, :137])
    z = m(ids)["logits"]
    torch.testing.assert_close(stream.initial, z[:, 136:137], atol=3e-5, rtol=2e-5)
    got = torch.cat([stream.step(x).clone() for x in ids[:, 137:].split(1, 1)], 1)
    torch.testing.assert_close(got, z[:, 137:], atol=2e-4, rtol=2e-4)
    with pytest.raises(ValueError):
        Stream(m, ids[:, :127])


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5),
    reason="SM75",
)
@torch.inference_mode()
def test_copy_step_and_sampling():
    from pure_f4_delta_ssm_v1_3.dynamic_keys import SuffixPolicy, discover

    from .decode import Stream
    from .sample import generate

    torch.manual_seed(108)
    model = RecurrentLM().cuda().eval()
    policy = SuffixPolicy().cuda().eval()
    ids = torch.randint(5, (1, 315), device="cuda")
    stream = Stream(model, ids[:, :139], policy)
    logits = model(ids)["logits"]
    full = policy(logits, discover(ids, alternatives=True)[0])
    got = torch.cat(
        [stream.initial] + [stream.step(t).clone() for t in ids[:, 139:].split(1, 1)], 1
    )
    torch.testing.assert_close(got, full[:, 138:], atol=2e-4, rtol=2e-4)
    assert generate(model, "R", 0) == "R"
    with pytest.raises(ValueError):
        generate(model, "", 1)


def test_scoring_categories():
    from .breakdown import categories

    data = torch.tensor(list(b"DUKE OF YORK:\nO love!\n"))
    masks = categories(data)
    assert (sum(masks.values()) == 1).all()
    assert masks["speaker"].sum() == 13
    assert masks["word_start"].sum() == 2
    assert masks["word_rest"].sum() == 3


def test_overlap_and_paired_windows():
    import numpy as np

    from .breakdown import paired_differences
    from .generation import longest

    assert longest(b"thou art my love", b"x my lover") == b" my love"
    assert longest(b"thou", b"abc") == b""
    blocks = {
        "duet": np.arange(217),
        "siso": np.arange(217) + 1,
        "light": np.arange(217) - 1,
    }
    result = paired_differences(blocks)
    assert result["light_minus_duet"]["resampled_95"] == [-1.0, -1.0]
    assert result["light_minus_siso"]["windows_won"] == 217

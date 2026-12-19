"""Causality and numerical contracts for learned retrieval."""

import pytest
import torch

from .errors import ErrorMemory
from .memory import KeyMemory
from .score import contrasts
from .turns import FEATURES, Director, candidates
from .verify import verify


def test_evidence():
    verify()


def test_recent_cast_and_open_option():
    names, features = candidates([b"EARLY"] + [b"A", b"B"] * 4, b"You there?")
    assert names == [None, b"B", b"A"]
    assert features.shape == (3, len(FEATURES))
    assert features[2, FEATURES.index("question_reply")] == 1


def test_repeat_guard():
    director = Director(b"", torch.zeros(len(FEATURES)), 11)
    scores = torch.zeros(1, 1, 256)
    for b in b"you are cold you are ":
        director.append(b, False)
    masked = director.guard(scores)
    assert masked[0, 0].isneginf().nonzero().flatten().tolist() == [ord("C"), ord("c")]
    assert scores.isfinite().all()
    director.append(ord("A"), True)
    assert director.guard(scores) is scores


def test_no_future_and_different_ending():
    torch.manual_seed(30)
    key = KeyMemory().eval()
    error = ErrorMemory().eval()
    ids = torch.arange(20).reshape(1, 20)
    h = torch.randn(1, 20, 192)
    h[:, 10] = h[:, 1]
    lp = torch.randn(1, 20, 256).log_softmax(-1)

    def result(n, mode="all"):
        p = key.read(h[:, :n], ids[:, :n], lp[:, :n], lp[:, :n], mode=mode)
        return p, error.read(h[:, :n], ids[:, :n], p, mode=mode)

    full = result(20)
    for n in (1, 4, 11, 19):
        for prefix, z in zip(result(n), full, strict=True):
            torch.testing.assert_close(prefix, z[:, :n], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(
                prefix.logsumexp(-1), torch.zeros(1, n), atol=1e-5, rtol=1e-5
            )
    for same in result(20, "same"):
        torch.testing.assert_close(same, lp, atol=1e-5, rtol=1e-5)
    assert full[0][0, 10, 2] > lp[0, 10, 2] + 1
    (-full[1][0, 10, 2]).backward()
    for model in (key, error):
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in model.parameters()
        )


def test_marginal_loss():
    torch.manual_seed(60)
    m = KeyMemory()
    x = torch.randint(6, (2, 24))
    h = torch.randn(2, 23, 192)
    lp = torch.randn(2, 23, 256).log_softmax(-1)
    y = x[:, 1:]
    target = lp.gather(-1, y[..., None]).squeeze(-1)
    idx = torch.arange(23).expand(2, -1)
    loss = m.loss(h, x[:, :-1], y, -target, idx, target, lp)
    ref = m.read(h, x[:, :-1], lp, lp).gather(-1, y[..., None])
    torch.testing.assert_close(loss, -ref.mean())


def test_distractors():
    text = (b"\n\nROMEO:\n" + b"x" * 700 + b"\n\nJULIET:\n" + b"y" * 130) * 5
    for a, b, n in contrasts(text):
        assert text[a - 6 : a] == text[b - 6 : b] and abs(a - b) >= 640 and n == 64
    assert contrasts(text)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5),
    reason="SM75",
)
@torch.inference_mode()
@pytest.mark.parametrize("signed", [False, True])
def test_ring(signed):
    from pure_f4_delta_ssm_v1_3.dynamic_keys import SuffixPolicy

    from ..decode import Stream
    from ..model import RecurrentLM
    from .memory import encode
    from .stream import Retrieval

    torch.manual_seed(712)
    model = RecurrentLM().eval().cuda()
    key = KeyMemory().eval().cuda()
    error = ErrorMemory().eval().cuda() if signed else None
    policy = SuffixPolicy().eval().cuda()
    x = torch.randint(32, 127, (1, 4112), device="cuda")
    h, bare, exact, _ = encode(model, x, policy)
    p = key.read(h, x, bare, exact)
    ref = error.read(h, x, p) if signed else p
    for n in (139, 4090, 4102):
        stream = Stream(model, x[:, :n], policy, retrieval=Retrieval(key, error))
        actual = torch.cat(
            [stream.initial]
            + [stream.step(t).clone() for t in x[:, n : n + 21].split(1, 1)],
            1,
        )
        torch.testing.assert_close(
            actual, ref[:, n - 1 : n + 21], atol=0.00025, rtol=0.00025
        )

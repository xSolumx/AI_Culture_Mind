"""Causal readout, lexical controls, rollovers and stored evidence."""

import pytest
import torch

from .gate import coefficients, features, fit, predict
from .plays import Exchange, pairs, parse
from .verify import verify


def test_archive():
    studies = verify()
    assert (
        sum(len(d["cases"]["matched"]) for n, d in studies.items() if n != "tiny")
        == 131
    )


def test_strict_matches_both_sides():
    def event(t, prefix, reply, speakers=("A", "B")):
        return Exchange(t, 24, speakers, frozenset(prefix), frozenset(reply))

    first = event(512, "ax", "a")
    ok = event(1200, "ay", "a")
    assert pairs([first, ok], True) == [(512, 24, 1200, 24)]
    assert not pairs([first, event(1200, "ay", "x")], True)
    assert not pairs([first, event(1200, "xy", "x")], True)
    assert pairs([first, event(1200, "xy", "x")], False)
    assert not pairs([first, event(1200, "ay", "a", ("B", "A"))], False)
    assert not pairs([first, event(1151, "ay", "a")], False)
    assert len(pairs([first, ok, event(1900, "ay", "a")], True)) == 1


def test_scene_boundary_and_joint_lines():
    scene = b"<h3>SCENE I</h3>"
    a = b"<A NAME=speech1><b>A</b></a>"
    b = b"<A NAME=speech2><b>B</b></a>"
    long = b"<A NAME=1.1.1>" + b"x" * 540 + b"</a>"
    short = b"<A NAME=1.1.2>one two three</a>"
    body, cases, stats = parse(scene + a + b + long + scene + a + short + b + short)
    assert body.startswith(b"A & B:\n")
    assert not cases
    assert stats["joined"] == 1


def test_gate_normalization_and_causality():
    torch.manual_seed(804)
    b, p, e = (torch.randn(2, 17, 256).log_softmax(-1) for _ in range(3))
    w = torch.zeros(3, 9)
    torch.testing.assert_close(predict(b, p, e, w), e)
    w[1:].normal_()
    ref = predict(b, p, e, w)
    z = predict(b[:, :8], p[:, :8], e[:, :8], w)
    torch.testing.assert_close(z, ref[:, :8])
    torch.testing.assert_close(z.logsumexp(-1), torch.zeros(2, 8), atol=1e-6, rtol=0)
    assert ((coefficients(features(b, p, e), w) - 1).abs() <= 1).all()


def test_parameter_controls():
    torch.manual_seed(67)
    b, p, e = (torch.randn(50, 8).log_softmax(-1) for _ in range(3))
    f = features(b, p, e)
    y = torch.randint(8, (50,))
    for kind in ("temperature", "static", "confidence", "evidence"):
        w = fit(b, p, e, f, y, y == 1, kind, 0.4)
        assert w.isfinite().all()
        assert not w[0, 1:].any()
        if kind == "temperature":
            assert torch.equal(predict(b, p, e, w).argmax(1), e.argmax(1))
        if kind in ("temperature", "static"):
            assert not w[:, 1:].any()
        if kind == "confidence":
            assert not w[:, 3:].any()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5),
    reason="SM75",
)
@torch.inference_mode()
def test_sm75_replay():
    from pure_f4_delta_ssm_v1_3.dynamic_keys import SuffixPolicy

    from ...model import RecurrentLM
    from ..errors import ErrorMemory
    from ..memory import KeyMemory, encode
    from ..sample import decoder

    torch.manual_seed(24)
    models = tuple(
        m.eval().cuda()
        for m in (RecurrentLM(), SuffixPolicy(), KeyMemory(), ErrorMemory())
    )
    m, policy, key, error = models
    w = torch.randn(3, 9, device="cuda") * 0.2
    w[0, 1:] = 0
    ids = torch.randint(32, 128, (1, 4103), device="cuda")
    h, b, exact, _ = encode(m, ids, policy)
    p = key.read(h, ids, b, exact)
    z = predict(b, p, error.read(h, ids, p), w)
    stream = decoder(models, ids[:, :4093], "error", gate=w)
    actual = torch.cat(
        [stream.initial] + [stream.step(t).clone() for t in ids[:, 4093:].split(1, 1)],
        1,
    )
    torch.testing.assert_close(actual, z[:, 4092:], atol=0.00025, rtol=0.00025)

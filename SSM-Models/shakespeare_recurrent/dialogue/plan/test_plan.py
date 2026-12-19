"""Checks independent of local checkpoints. Exercise actual SM75 where available."""

import pytest
import torch

from ...model import RecurrentLM
from ..memory import capture
from .edit import changes
from .model import SPAN, Planner, examples, history, pooled
from .phrases import admissible
from .sample import scene
from .score import index, metric
from .search import Decode, Lexicon
from .verify import verify
from .word import START, Word, prefix


def test_evidence():
    verify()


def test_restricted_edit_preserves_content_words():
    lex = Lexicon(
        b"Why, what wouldst thou do there before I juliet? I shall be gone. I must be gone."
    )
    assert b"I shall be gone." in list(changes(lex, b"I must be gone."))
    assert not any(
        b"juliet" in line
        for line in changes(lex, b"Why, what wouldst thou do there before I come?")
    )


@torch.inference_mode()
def test_word_prefix_and_plan_boundary():
    x = prefix(b"FIRST:\nI know.\n\nNEXT:\n", {b"i": 4, b"know": 5, b".": 6})
    assert x[-4:] == [4, 5, 6, START] and not any(x[:-4])
    m = Word(9).eval()
    z = torch.randn(1, 64)
    data = torch.tensor([x + [6, 7]])
    y, _ = m(data, z)
    bare, _ = m(data, None)
    torch.testing.assert_close(y[:, :-3], bare[:, :-3])
    assert not torch.allclose(y[:, -3], bare[:, -3])
    a, st = m(data[:, :-2], z)
    b, _ = m(data[:, -2:], None, st)
    torch.testing.assert_close(torch.cat((a, b), 1), y, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("width", [7, 126, 175])
@torch.inference_mode()
def test_step_matches_full(width):
    torch.manual_seed(width)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = RecurrentLM().to(device).eval()
    net = Planner().to(device).eval()
    net.out.weight.normal_(0, 0.05)
    z = net(torch.randn(1, 4, 69, device=device), 3)
    prefix = torch.randint(0, 256, (1, width), device=device)
    suffix = torch.randint(0, 256, (3, 6), device=device)
    dec = Decode(m, net, z, prefix, 3)
    result = torch.stack([dec.initial, *[dec.step(x) for x in suffix.T]], 1)
    with capture(m) as buf:
        logits = m(torch.cat((prefix.expand(3, -1), suffix), 1))["logits"]
    ref = logits + net.residual(buf[0], z)
    torch.testing.assert_close(result, ref[:, width - 1 :], atol=2e-5, rtol=2e-5)
    assert dec.k.shape[2] == min(width + 6, 128)


def test_complete_targets_causal_history_and_no_trailing_fragment():
    p = b"X" * 540 + b"\n\nROMEO:\nStay, Juliet?\n\nJULIET:\n"
    left, right = (
        examples(p + b"y" * SPAN + w + b"\n\nOTHER:\nunclosed")[-1]
        for w in (b"!", b"?")
    )
    assert left[0] == right[0] and len(left[0]) == 512
    assert history(left[0])[-1][1][:4] == [0, 1, 1, 1]
    assert left[1] != right[1] and left[1][:SPAN] == right[1][:SPAN]
    model = RecurrentLM().eval()
    embeddings = pooled(model, [left[1], right[1], b"test"])
    assert not torch.allclose(embeddings[0], embeddings[1])
    torch.testing.assert_close(
        embeddings[2], pooled(model, [b"test"])[0], atol=1e-5, rtol=1e-5
    )
    with pytest.raises(ValueError):
        history(p + b"answer")


def test_assignment_uses_two_sides_and_ignores_tied_wins():
    assert list(index([(512, 12, 1220, 20)], True)) == [
        (512, 512, 12),
        (512, 1220, 12),
        (1220, 1220, 20),
        (1220, 512, 20),
    ]
    r = metric(torch.tensor([1, 4, 3, 1, 2, 1, 4, 5]), True)
    assert r["delta"] == [1, 0] and r["wins"] == 1 and r["real"] == 2.5


def test_novelty_and_scene():
    lex = Lexicon(
        b"FIRST:\nAnd I stood alone in the rain.\n\nSECOND:\nThe day is come."
    )
    assert not admissible(lex, b"", b"I stood alone in the rain!")
    assert lex.longest([b"i", b"stood", b"there"]) == 2
    assert not admissible(lex, b"I stood there", b"I stood there for a day.")
    with pytest.raises(ValueError):
        list(scene(None, b"FIRST:\nNo second role.", 1, 41, 1, 0.77))

    class Dummy:
        def write(self, prefix, seed, batch, temp):
            return {"planned": {"text": str(seed)}, "prefix": prefix}

    rows = list(scene(Dummy(), b"A:\nHi!\n\nB:\n", 3, 41, 1, 0.77))
    assert rows[-1]["prefix"].endswith(b"B:\n41\n\nA:\n42\n\nB:\n")

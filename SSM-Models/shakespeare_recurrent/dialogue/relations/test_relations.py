"""Exact contracts for state, composition, causality, and the intervention controls."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from .discover import Completed, complete
from .exchange import Exchange, third_parties
from .policy import Policy, edit, graphs, inputs, oracle
from .shared import OPS, Shared
from .speech import NEW, WINDOW, dataset
from .state import Bind, accumulate
from .stories import FORMS, VERBS, VOCAB, forks, lexicon, random_graph
from .stress import acyclic, paired


def book():
    return lexicon("\n".join(p.format(v) for p in FORMS for v in VERBS).encode())


def test_parallel_state_and_gradients():
    torch.manual_seed(42)
    w = torch.rand(2, 19, 15, dtype=torch.float64, requires_grad=True)
    v = torch.rand(2, 19, 6, dtype=torch.float64, requires_grad=True)
    state = torch.zeros(2, 15, 6, dtype=torch.float64)
    state[..., -1] = 1
    for s, y in zip(w.unbind(1), v.unbind(1), strict=True):
        state = state * (1 - s[..., None]) + s[..., None] * y[:, None, :]
    result = accumulate(w, v)
    torch.testing.assert_close(result, state)
    for a, b in zip(
        torch.autograd.grad(result.square().sum(), (w, v)),
        torch.autograd.grad(state.square().sum(), (w, v)),
        strict=True,
    ):
        torch.testing.assert_close(a, b)


def test_no_path_or_form_leakage_and_missing():
    rng = np.random.default_rng(2)
    a = random_graph(rng, 128, 7, 3)
    assert not ((a.path[:, :-1] == 0) & (a.path[:, 1:] == 1)).any()
    assert not ((a.verb < 2) & (a.form == 1)).any()
    b = random_graph(rng, 128, 14, 6, True)
    assert (b.path[:, :2] == [0, 1]).all()
    assert ((b.verb < 2) & (b.form == 1)).any()
    hit = b.truth() == b.cast
    assert hit.any() and (hit[:, 1:] >= hit[:, :-1]).all()


def test_paired_worlds():
    rng = np.random.default_rng(701)
    for cut in range(6):
        a, b, c, d = forks(rng, 48, 6, cut)
        assert np.all(a.truth()[:, :cut] == b.truth()[:, :cut])
        assert np.all(a.truth()[:, cut:] != b.truth()[:, cut:])
        assert (a.truth() == c.truth()).all() and (a.truth() == d.truth()).all()
        x, u = a.surface(book())
        y, v = b.surface(book())
        assert (u == v).all() and (x[:, -1] == y[:, -1]).all()
        assert (np.sort(x, axis=1) == np.sort(y, axis=1)).all()
        assert ((x != y).sum(axis=(1, 2)) == 2).all()
        assert (a.reverse().truth()[:, -1] != a.truth()[:, -1]).all()


def test_permutation_equivariance_and_sink():
    torch.manual_seed(91)
    rng = np.random.default_rng(1)
    a = random_graph(rng, 8, 7, 3)
    permutation = rng.permutation(a.cast)
    b = replace(
        a,
        start=permutation[a.start],
        source=permutation[a.source],
        target=permutation[a.target],
    )
    net = Bind(len(VOCAB), len(VERBS))
    p = net(*a.inputs(book(), "cpu"))
    q = net(*b.inputs(book(), "cpu"))
    torch.testing.assert_close(p, q[:, :, np.append(permutation, a.cast)])
    torch.testing.assert_close(p.sum(-1), torch.ones_like(p[..., 0]))
    assert (p[:, 1:, -1] >= p[:, :-1, -1] - 1e-6).all()


def test_invisible_target_and_no_scene_crossing():
    scene = [(b"ABC"[i % 3 : i % 3 + 1], b"here?") for i in range(WINDOW)]
    first, spans = dataset([scene, scene + [(b"D", b"hello!")]], {}, "cpu")
    second, _ = dataset([scene + [(b"B", b"secret")]], {}, "cpu")
    assert spans == [1] and first.answer.item() == NEW and second.answer.item() == 1
    for a, b in zip(first.inputs(), second.inputs(), strict=True):
        assert torch.equal(a, b)


def test_reset_is_one_read_for_identical_weights():
    torch.manual_seed(123)
    scene = [(b"ABC"[i % 3 : i % 3 + 1], b"here?") for i in range(22)]
    b, _ = dataset([scene], {b"here": 2}, "cpu")
    net = Exchange(3, 3).eval()
    single = Exchange(3, 1).eval()
    single.load_state_dict(net.state_dict())
    one = single(*b.inputs())
    repeated, paths = net(*b.inputs(), intervention="reset", trace=True)
    torch.testing.assert_close(one, repeated)
    torch.testing.assert_close(paths, paths[:, :1].expand_as(paths))
    assert torch.isneginf(one[:, 3:NEW]).all()
    assert torch.isfinite(one[:, [0, 1, 2, NEW]]).all()


def test_no_words_invariance():
    scene = [(b"ABC"[i % 3 : i % 3 + 1], b"here?") for i in range(22)]
    b, _ = dataset([scene], {b"here": 2}, "cpu")
    net = Exchange(3, 3, False).eval()
    before = net(*b.inputs())
    b.hits.fill_(1)
    b.words.zero_()
    torch.testing.assert_close(before, net(*b.inputs()))


def test_third_party_must_be_visible_and_distinct():
    ids = torch.tensor([[0, 1, 2, 1, 0, 3]])
    seen = (ids[..., None] == torch.arange(5)).float()
    names = torch.ones_like(seen)
    third = third_parties(seen, names)
    assert third[0, 0].sum() == 0
    assert third[0, 1, 0] == 1
    assert third[0, -1].tolist() == [0, 0.5, 0.5, 0, 0]
    assert ((seen[:, 1:] + seen[:, :-1]) * third).sum() == 0
    assert third[:, :, 3:].sum() == 0


def test_disabled_route_and_absent_mentions_agree():
    scene = [(b"ABC"[i % 3 : i % 3 + 1], b"here?") for i in range(22)]
    b, _ = dataset([scene], {b"here": 2}, "cpu")
    net = Exchange(3, 3, False, True, True).eval()
    torch.testing.assert_close(
        net(*b.inputs()), net(*b.inputs(), intervention="no_route")
    )


def test_next_verb_is_unobserved_and_counterfactuals_preserve_facts():
    rng = np.random.default_rng(302)
    a, b = edit(graphs(rng, 64, 7), rng)
    x, y = oracle(a, 6), oracle(b, 6)
    assert a.path.shape == (64, 1)
    assert (x[:, 0, 0] == y[:, 0, 0]).all()
    assert (x[:, 0, 1] != y[:, 0, 1]).all()
    s, w = a.surface(book())
    t, v = b.surface(book())
    assert (s == t).all()
    assert (np.sort(w, axis=1) == np.sort(v, axis=1)).all()
    assert ((w != v).sum((1, 2)) == 2).all()
    net = Policy()
    args = inputs(a, book(), 6, "cpu")
    out = net(*args)
    assert out.shape == (64, 6, 7, 6)
    assert (out.sum((-1, -2)) <= 1.00001).all()
    for control in ("fixed", "shuffle"):
        torch.testing.assert_close(
            out[:, 0].sum(-1), net(*args, control=control)[:, 0].sum(-1)
        )


def test_oracle_matches_independent_dictionary():
    g = graphs(np.random.default_rng(649), 12, 7)
    truth = oracle(g, 8)
    for i in range(len(g.start)):
        events = zip(g.source[i], g.target[i], g.verb[i], g.form[i], strict=True)
        table = {(s, k): (t, (k + f + 1) % 6) for s, t, k, f in events}
        state = (g.start[i], g.path[i, 0])
        for expected in truth[i]:
            state = table[state]
            assert tuple(expected) == state


def test_stress_sets():
    rng = np.random.default_rng(321)
    g = acyclic(rng, 128, 24)
    visited = np.column_stack([g.start, oracle(g, 24)[:, :, 0]])
    assert (np.diff(np.sort(visited, axis=1), axis=1) > 0).all()
    a, b = paired(rng, 128)
    assert (a.verb % 2 != a.form).all()
    assert ((b.verb % 2 == b.form).sum(1) == 1).all()
    x, y = oracle(a, 3), oracle(b, 3)
    assert (x[:, 0, 0] == y[:, 0, 0]).all()
    assert (x[:, 0, 1] != y[:, 0, 1]).all()


def test_shared_action_rotation_and_gradients():
    rng = np.random.default_rng(321)
    g = graphs(rng, 8, 7)
    for op in OPS:
        model = Policy()
        model.bind = Shared(op)
        p = model(*inputs(g, book(), 3, "cpu"))
        (-p[:, -1, 0].sum(-1).log().mean()).backward()
        for param in model.parameters():
            assert param.grad is not None and torch.isfinite(param.grad).all()
        offset = model.bind.offset
        if op == "cyclic":
            for i in range(6):
                assert torch.equal(offset[i], torch.arange(6).roll(i))
        elif op == "wrong":
            assert offset[0].tolist() != list(range(6))


def test_recover_blind_order_or_refuse():
    rng = np.random.default_rng(37)
    for _ in range(20):
        pi = rng.permutation(6)
        edges = [
            (f, pi[i], pi[(i + 1 + f) % 6])
            for i in range(6)
            for f in range(3)
            if i % 2 != f
        ]
        rng.shuffle(edges)
        table, _, _ = complete(edges)
        for f in range(3):
            assert (table[f, pi] == np.roll(pi, -1 - f)).all()
    with pytest.raises(ValueError, match="found 0"):
        complete([*edges, (2, pi[0], pi[0])])
    with pytest.raises(ValueError, match="found 60"):
        complete([(f, 0, 1) for f in range(3)])


def test_completion_preserves_binding():
    phrases = torch.tensor(book())
    net = Shared("dense")
    patterns = phrases[0, :][:, [0, 2]]
    table = torch.arange(6).expand(3, -1)
    new = Completed(net, patterns, table)
    torch.testing.assert_close(net(phrases)[..., :11], new(phrases)[..., :11])
    torch.testing.assert_close(
        net(phrases)[..., 4:10].softmax(-1), new(phrases)[..., -6:].softmax(-1)
    )


def test_anchored_state_matches_person_reset():
    scene = [(b"ABC"[i % 3 : i % 3 + 1], b"here?") for i in range(22)]
    b, _ = dataset([scene], {b"here": 2}, "cpu")
    model = Exchange(3, 3, False, True, anchored=True).eval()
    ordinary = Exchange(3, 3, False, True).eval()
    ordinary.load_state_dict(model.state_dict())
    torch.testing.assert_close(
        model(*b.inputs()), ordinary(*b.inputs(), intervention="reset_person")
    )
    torch.testing.assert_close(
        model(*b.inputs(), intervention="reset_content"),
        ordinary(*b.inputs(), intervention="reset"),
    )

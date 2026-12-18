"""Targeted contracts for retrieval, hidden address discovery and compiled replay."""

import itertools
import json

import numpy as np
import pytest
import torch

from .audit import mapping, pairs, reference, uncompiled
from .cohort import HERE, digest
from .compiler import Program, agreement, close, lookup, vocabulary
from .infer import feasible
from .model import AddressModel, answer_loss, last_match
from .world import endpoints, law


def test_marginal_likelihood_and_gradients():
    p = torch.tensor([[0.5, 0.4, 0.25]], dtype=torch.float64, requires_grad=True)
    logits = p.logit()
    assert torch.allclose(
        last_match(logits).exp(), p.new_tensor([[0.225, 0.3, 0.25, 0.225]])
    )
    loss = answer_loss(logits, torch.tensor([[5, 3, 5]]), torch.tensor([5]))
    assert loss.exp().item() == pytest.approx(1 / 0.475)
    loss.backward()
    assert torch.all(p.grad != 0)
    assert torch.isfinite(last_match(torch.tensor([[1000.0, -1000.0, 1000.0]]))).all()


@pytest.mark.parametrize("name", ["q8", "s3", "d4"])
def test_blind_closure_and_tied_scores(name):
    truth = law(name, 89)
    words = vocabulary(4, 4).numpy()
    ids = endpoints(truth, words)
    same = ids[:, None] == ids
    p = close(same, 4)
    assert mapping(p.transitions, truth) is not None
    wrong = p.transitions.copy()
    wrong[3, 0] = (wrong[3, 0] + 1) % len(truth)
    assert mapping(wrong, truth) is None
    candidates = feasible(same.astype(float), 4)
    assert len(candidates) == 1
    np.testing.assert_array_equal(candidates[0][2].transitions, p.transitions)
    broken = same.copy()
    i, j = np.argwhere(np.triu(same, 1))[0]
    broken[i, j] = broken[j, i] = False
    with pytest.raises(ValueError, match="nontransitive"):
        close(broken, 4)
    np.testing.assert_array_equal(agreement(broken), same)


def test_no_silent_merges():
    with pytest.raises(ValueError, match="trivial"):
        close(np.ones((341, 341), dtype=bool), 4)
    assert feasible(np.ones((341, 341)), 4) == []
    with pytest.raises(ValueError, match="finite"):
        feasible(np.full((341, 341), np.nan), 4)
    # A pair with exactly half overlap stays separate under the strict rule.
    r = np.array([[1, 0, 1], [0, 1, 1], [1, 1, 1]], dtype=bool)
    assert not agreement(r)[0, 1]


def test_feasible_matches_exhaustive_threshold_search():
    # Cyclic order four and its quotient both give valid interpretations.
    # Depth five gives even the three-zero class two extension witnesses.
    xs = vocabulary(2, 5).numpy()
    labels = (xs == 0).sum(-1) % 4
    diff = labels[:, None] - labels
    rng = np.random.default_rng(88)
    scores = 0.4 * (diff % 2 == 0) + 0.4 * (diff == 0)
    noise = rng.uniform(size=scores.shape) * 0.05
    scores += noise + noise.T
    np.fill_diagonal(scores, 1)
    want = set()
    for t in np.unique(scores):
        try:
            p = close(scores >= t, 2)
        except ValueError:
            continue
        want.add(p.transitions.tobytes())
    got = feasible(scores, 2)
    assert {p.transitions.tobytes() for _, _, p in got} == want
    assert len(got) == 2


def test_variable_suffixes_do_not_collide():
    names = torch.tensor([[[-1, -1, -1, 0], [-1, -1, 2, 0], [-1, -1, -1, 0]]])
    values = torch.tensor([[0, 7]])
    assert lookup(names, torch.tensor([[3, 3, 3]]), values).item() == 0
    assert lookup(names, torch.tensor([[4, 3, 3]]), values).item() == -1
    names[:, 1] = names[:, 0]
    assert lookup(names, torch.tensor([[3, 3, 3]]), values).item() == 7
    with pytest.raises(ValueError, match="reserved"):
        lookup(names, torch.tensor([[255, 3, 3]]), values)


@pytest.mark.parametrize("view", ["spin", "vector"])
def test_parallel_and_sequential(view):
    torch.manual_seed(123)
    model = AddressModel(4, view).double()
    x = torch.randint(4, (20, 7, 7))
    values = torch.arange(6)[None].expand(20, -1)
    names = torch.zeros((20, 7, 4), dtype=torch.long)
    pred = uncompiled(model, x, names, values)
    idx = torch.where(model(x) >= 0, values, -1).amax(-1)
    assert torch.equal(pred, idx)
    loss = answer_loss(model(x), values, torch.arange(20) % 6)
    loss.backward()
    assert model.angles.grad.isfinite().all() and model.angles.grad.norm() > 0


def test_saved_graphs_match_independent_oracle():
    path = HERE / "artifacts" / "addresses_sm75.json"
    cohort = json.loads(path.read_text())
    audit = json.loads((HERE / "artifacts" / "retrieval_sm75.json").read_text())
    assert digest(path) == audit["source_sha256_lf"]
    for row in cohort["rows"]:
        p = Program(**{k: np.array(v) for k, v in row["compiled"].items()})
        truth = law(row["world"], row["seed"])
        labels = mapping(p.transitions, truth)
        assert labels
        for i, j in itertools.product(range(len(labels)), repeat=2):
            assert np.array_equal(p.table[i, p.table[j]], p.table[p.table[i, j]])
        words, names, values = pairs(truth, row["seed"] + 200, 31, count=12)
        expected = reference(names, endpoints(truth, words), values)
        pred = lookup(
            torch.tensor(names), torch.tensor(p.keys(words)), torch.tensor(values)
        )
        np.testing.assert_array_equal(pred.numpy(), expected)


def test_byte_7_prefix_collision_and_zero_padding():
    # D4 seed 3527. [7] + address 7 used to match the start of [7,7].
    names = torch.tensor([[[-1, -1, 7, 7], [-1, -1, -1, 7]]])
    assert lookup(names, torch.tensor([[5, 7]]), torch.tensor([[11]])).item() == -1
    names[0, 0, 2] = 0
    assert lookup(names, torch.tensor([[7, 7]]), torch.tensor([[11]])).item() == -1
    assert (
        lookup(
            names[:, 1:], torch.tensor([[7]]), torch.empty((1, 0), dtype=torch.long)
        ).item()
        == -1
    )


def test_every_binary_name_and_address_pair():
    small = [
        [-1] * (4 - w) + list(v)
        for w in range(1, 5)
        for v in itertools.product(range(2), repeat=w)
    ]
    frame = [(x, k) for x in small for k in range(2)]
    queries = list(itertools.product(frame, repeat=2))
    names = torch.tensor([[a[0], b[0]] for a, b in queries])
    keys = torch.tensor([[a[1], b[1]] for a, b in queries])
    expected = torch.tensor([int(a == b) - 1 for a, b in queries])
    assert torch.equal(
        lookup(names, keys, torch.zeros(len(queries), 1, dtype=torch.long)), expected
    )


def test_order_loss_and_replay():
    from .order import objective
    from .replay import replay

    v = torch.tensor([[1, 2], [1, 2]])
    logits = torch.full((2, 2), 20.0)
    y = torch.tensor([1, 2])
    assert objective(logits, torch.tensor([-20.0, 20.0]), v, y) < 1e-6
    assert objective(logits, torch.tensor([20.0, -20.0]), v, y) > 10
    candidate = {"transitions": [[1, 0], [0, 1]]}
    data = (torch.tensor([[[0], [1], [0]]]), v[:1], y[:1])
    assert replay([candidate], data)[0] == 0
    assert replay([candidate, candidate], data)[0] is None
    assert replay([candidate], (*data[:2], y[1:]))[0] is None


def test_shakespeare_contexts_are_strictly_before_each_occurrence():
    from pure_f4_delta_ssm_v1_3.dynamic_keys import discover

    from .shakespeare import contexts

    raw = b"abcdXY?pqrsXY!"
    tokens = torch.tensor([list(raw)])
    distances = discover(tokens, alternatives=True)[0].alternatives[..., 1]
    windows = contexts(tokens, distances)
    first, second = windows[0, -2, 1].tolist()
    assert bytes(first) == b"pqrs" and bytes(second) == b"abcd"
    assert windows[0, 5, 1].eq(256).all()
    other = tokens.clone()
    other[0, -1] = 13
    assert torch.equal(windows[:, :-1], contexts(other, distances)[:, :-1])


def test_demo_uses_no_raw_identity_shortcut():
    from .demo import example_program, read

    program = example_program()
    for second, want in [("2121", 42), ("2112", 17)]:
        writes = [("A", "012", 17), ("A", second, 42), ("BA", "1212", 9)]
        assert read(program, writes, ("A", "1212"))[1] == want


def test_walk_after_relabel_and_first_link_edit():
    from .path_audit import compiled_edges, walk
    from .paths import draw, trace

    saved = json.loads((HERE / "artifacts" / "order_sm75.json").read_text())
    for row in saved["rows"]:
        truth = law(row["world"], row["seed"])
        visible, pool = draw(np.random.default_rng(71), truth, 6, 7, 12, 24, long=True)
        links, _, _, dest, start, _ = visible
        ids = endpoints(truth, pool)
        for group in range(len(truth)):
            assert (ids[links] == group).any(-1).all()
        t = np.asarray(row["options"][row["winner"]]["transitions"])
        policy = (np.array(row["decision_logits"]) > 0).astype(int)
        for i in range(2):
            edges, keys = compiled_edges(visible, pool, t)
            path = walk(visible, edges, keys, policy)
            want, slots, _ = trace(visible, pool, truth, row["newest_symbol"])
            np.testing.assert_array_equal(path, want)
            if i == 0:
                first = path[:, 0].copy()
                dest[np.arange(len(start)), start, slots[:, 0]] = (first + 1) % 7
            else:
                assert np.all(path[:, 0] != first)


def test_no_gradient_on_masked_answers():
    from .order import objective
    from .paths import transition_probabilities

    x = torch.zeros(2, 3, requires_grad=True)
    loss = objective(
        x,
        torch.zeros(2),
        torch.tensor([[0, 1, 2], [0, 1, 2]]),
        torch.tensor([-1, 1]),
        hide_missing=True,
    )
    loss.backward()
    assert x.grad[0].eq(0).all() and x.grad[1].abs().sum() > 0
    p = transition_probabilities(x.detach()[None, :, None, :], torch.zeros(1, 2))
    assert torch.allclose(p.sum(-1), torch.full((1, 2, 1), 0.875))


def test_only_final_value_enters_walker_loss():
    from .paths import draw, loss, trace

    torch.manual_seed(79)
    model = AddressModel(4, "spin")
    choice = torch.zeros(2, requires_grad=True)
    truth = law("d4", 79)
    visible, pool = draw(np.random.default_rng(81), truth, 24, 6, 10, 3)
    y = trace(visible, pool, truth, 1)[-1]
    batch = tuple(torch.from_numpy(x) for x in (*visible, y))
    nll = loss(model, choice, torch.from_numpy(pool), batch)
    nll.backward()
    assert torch.isfinite(nll) and nll > 0
    assert choice.grad.abs().sum() > 0 and model.angles.grad.abs().sum() > 0


def test_editable_map_both_paths_and_missing_link():
    from .walk_demo import walk

    graph = json.loads((HERE / "example_map.json").read_text())
    assert walk(graph)[0::2] == (["Harbor", "Tower", "Orchard", "Library"], 42)
    graph["queries"][0][0] = 0
    assert walk(graph)[0::2] == (["Harbor", "Orchard", "Tower", "Mill"], 17)
    graph["links"] = []
    assert walk(graph)[0::2] == (["Harbor", None], None)


def test_exported_demo_uses_saved_model():
    from .walk_demo import learned

    table, logits = learned()
    source = (HERE / "walker.html").read_text(encoding="utf-8")
    embedded = json.loads(source.split("const data=", 1)[1].split(";", 1)[0])
    assert embedded == {
        "map": json.loads((HERE / "example_map.json").read_text()),
        "table": table,
        "logits": logits,
    }


def test_artifact_integrity_and_paired_outcomes():
    art = HERE / "artifacts"
    assert (art / "SHA256SUMS").read_text().splitlines() == [
        f"{digest(p)}  {p.name}" for p in sorted(art.glob("*.json"))
    ]
    for name, passes in (("balance", 0), ("balance_vector", 8)):
        rows = json.loads((art / f"{name}_sm75.json").read_text())["rows"]
        assert len(rows) == 18
        for training, expected, missing in (
            ("mixed", 9, 51200),
            ("present", passes, 0),
        ):
            group = [r for r in rows if r["training"] == training]
            assert len({(r["world"], r["seed"]) for r in group}) == 9
            assert all(r["missing"] == missing for r in group)
            assert sum(r["passed"] for r in group) == expected

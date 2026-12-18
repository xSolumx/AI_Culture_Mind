from dataclasses import asdict

import pytest
import torch

from .lean_history import LENGTHS, SUFFIX, history_batches
from .lean_survival import distance, ordered_norm
from .analyze_lean_quality import score_check, target_digest, verdict
from .benchmark_train import _file_sha256
from .lean_quality import COUNTS, DEAD, DECAY, FULL, MAMBA, SEEDS, check_cell, check_pair, configuration


def test_local_evidence_requires_both_controls_and_external_gate_is_separate():
    scores = {seed: {FULL: 2.7, DEAD: 2.72, DECAY: 2.71, MAMBA: 2.6} for seed in SEEDS}
    assert verdict(scores)["positive_local_evidence"]
    assert not verdict(scores)["quality_beats_mamba2"]
    for seed in SEEDS:
        scores[seed][DECAY] = 2.701
        scores[seed][MAMBA] = 2.72
    assert not verdict(scores)["positive_local_evidence"]
    assert verdict(scores)["quality_beats_mamba2"]
    scores[SEEDS[0]][MAMBA] = 2.7
    assert not verdict(scores)["quality_beats_mamba2"]
    scores[SEEDS[0]][DEAD] = float("nan")
    with pytest.raises(ValueError):
        verdict(scores)
    del scores[SEEDS[0]]
    with pytest.raises(ValueError):
        verdict(scores)


def test_paired_source_stream_and_checkpoint_guards(tmp_path):
    cfg = configuration(SEEDS[0], FULL)
    path = tmp_path / "example.pt"
    path.write_bytes(b"original")
    row = dict(name=FULL, parameters=COUNTS[FULL], execution="eager",
               optimizer={"name": "adamw"}, maximum_preclip_gradient_norm=1,
               initial_nats_per_byte=5, final_bits_per_byte=3,
               checkpoint=str(path), checkpoint_sha256=_file_sha256(path),
               training_target_sha256="a", initial_parameters_sha256="b")
    cell = dict(row=row, config=asdict(cfg), metadata={"revision": "example"})
    check_cell(cell, cell["metadata"], cfg, FULL)
    with pytest.raises(ValueError):
        check_cell(cell, {}, cfg, FULL)
    for key in ("training_target_sha256", "initial_parameters_sha256"):
        with pytest.raises(ValueError):
            check_pair([row, {**row, key: "mismatch"}])
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        check_cell(cell, cell["metadata"], cfg, FULL)
    stream = torch.arange(512)
    assert target_digest(cfg, stream) != target_digest(configuration(SEEDS[1], FULL), stream)


def test_validation_replay_requires_agreement():
    score_check(2.7, 2.7000001)
    for invalid in (2.7001, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            score_check(2.7, invalid)


def test_history_sweep_matches_disjoint_targets_and_next_byte_alignment():
    stream = torch.arange(10_000)
    reference = None
    for length in LENGTHS:
        samples = list(history_batches(stream, length))
        for x, y in samples:
            assert x.shape == y.shape == (4, length)
            assert torch.equal(y, x + 1)
        targets = torch.cat([y[:, -SUFFIX:] for _, y in samples])
        assert targets.unique().numel() == targets.numel()
        if reference is not None:
            assert torch.equal(targets, reference)
        reference = targets


def test_survival_norm_chronology_and_prediction_distance():
    torch.manual_seed(80)
    matrices = torch.randn(3, 8, 3, 3, dtype=torch.float64)
    product = torch.eye(3, dtype=torch.float64)
    for step in matrices.unbind(dim=1):
        product = step @ product
    torch.testing.assert_close(ordered_norm(matrices), torch.linalg.matrix_norm(product, ord=2))
    with pytest.raises(ValueError):
        ordered_norm(matrices[:, :3])
    p = torch.tensor([[[0.75, 0.25]]]).log()
    y = torch.tensor([[0]])
    assert distance(p, p, y)["mean_tv"] == 0.0
    result = distance(p, p.flip(-1), y)
    assert result["argmax_flips"] == 1
    assert result["mean_tv"] == pytest.approx(0.5)

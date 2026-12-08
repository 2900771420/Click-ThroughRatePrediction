from __future__ import annotations

import json

import numpy as np
import pytest
from scipy import sparse

from src.models.ftrl_proximal import FTRLProximal


def test_first_update_matches_hand_calculation() -> None:
    model = FTRLProximal(
        dimension=2,
        alpha=1.0,
        beta=1.0,
        l1=0.0,
        l2=0.0,
        fit_intercept=False,
    )
    matrix = sparse.csr_matrix([[1.0, 0.0]])

    stats = model.partial_fit(matrix, np.array([1], dtype=np.int8))

    assert model.z[0] == pytest.approx(-0.5)
    assert model.n[0] == pytest.approx(0.25)
    assert model.weights_for_indices(np.array([0]))[0] == pytest.approx(1 / 3)
    assert stats.mean_log_loss == pytest.approx(np.log(2))
    assert model.samples_seen == 1


def test_l1_threshold_keeps_inactive_weight_at_zero() -> None:
    model = FTRLProximal(
        dimension=2,
        alpha=0.5,
        beta=1.0,
        l1=1.0,
        l2=0.5,
        fit_intercept=False,
    )
    model.z[:] = [0.75, -1.5]
    model.n[:] = [0.25, 0.25]

    weights = model.weights_for_indices(np.array([0, 1]))

    assert weights[0] == 0.0
    expected = -(-1.5 + 1.0) / ((1.0 + 0.5) / 0.5 + 0.5)
    assert weights[1] == pytest.approx(expected)


def test_set_alpha_preserves_state_and_changes_learning_rate() -> None:
    model = FTRLProximal(4, 0.1, 1.0, 0.0, 0.0)
    model.z[:] = [1.0, 2.0, 3.0, 4.0]
    model.n[:] = [0.5, 1.0, 1.5, 2.0]
    original_z = model.z.copy()
    original_n = model.n.copy()

    model.set_alpha(0.085)

    assert model.alpha == pytest.approx(0.085)
    assert np.array_equal(model.z, original_z)
    assert np.array_equal(model.n, original_n)
    with pytest.raises(ValueError, match="大于零"):
        model.set_alpha(0.0)


def test_zero_feature_rows_update_only_intercept() -> None:
    model = FTRLProximal(
        dimension=4,
        alpha=1.0,
        beta=1.0,
        l1=0.0,
        l2=0.0,
        fit_intercept=True,
    )
    matrix = sparse.csr_matrix((2, 4), dtype=np.float64)

    model.partial_fit(matrix, np.array([1, 0], dtype=np.int8))

    assert np.count_nonzero(model.z) == 0
    assert np.count_nonzero(model.n) == 0
    assert model.intercept_n > 0
    assert np.isfinite(model.predict_proba(matrix)).all()


def test_duplicate_hash_indices_are_merged_before_update() -> None:
    duplicate = sparse.csr_matrix(
        (
            np.array([1.0, 2.0]),
            np.array([1, 1]),
            np.array([0, 2]),
        ),
        shape=(1, 4),
    )
    merged = sparse.csr_matrix(([3.0], ([0], [1])), shape=(1, 4))
    first = FTRLProximal(4, 1.0, 1.0, 0.0, 0.0, fit_intercept=False)
    second = FTRLProximal(4, 1.0, 1.0, 0.0, 0.0, fit_intercept=False)

    first.partial_fit(duplicate, np.array([1], dtype=np.int8))
    second.partial_fit(merged, np.array([1], dtype=np.int8))

    assert np.array_equal(first.z, second.z)
    assert np.array_equal(first.n, second.n)


def test_probability_clipping_prevents_exact_zero_or_one() -> None:
    model = FTRLProximal(
        dimension=2,
        alpha=1.0,
        beta=1.0,
        l1=0.0,
        l2=0.0,
        fit_intercept=False,
        probability_clip=1e-5,
    )
    model.z[:] = [-1e12, 1e12]
    matrix = sparse.csr_matrix([[1.0, 0.0], [0.0, 1.0]])

    probabilities = model.predict_proba(matrix)

    assert probabilities[0] == pytest.approx(1.0 - 1e-5)
    assert probabilities[1] == pytest.approx(1e-5)


def test_non_finite_matrix_and_labels_are_rejected() -> None:
    model = FTRLProximal(2, 1.0, 1.0, 0.0, 0.0)
    invalid_matrix = sparse.csr_matrix([[np.nan, 0.0]])
    valid_matrix = sparse.csr_matrix([[1.0, 0.0]])

    with pytest.raises(ValueError, match="非有限"):
        model.partial_fit(invalid_matrix, np.array([1]))
    with pytest.raises(ValueError, match="非有限"):
        model.partial_fit(valid_matrix, np.array([np.nan]))
    with pytest.raises(ValueError, match="零和一"):
        model.partial_fit(valid_matrix, np.array([2]))


def test_checkpoint_restores_predictions_and_continued_training(tmp_path) -> None:
    first = FTRLProximal(
        dimension=4,
        alpha=0.2,
        beta=1.0,
        l1=0.1,
        l2=0.5,
        fit_intercept=True,
    )
    initial_matrix = sparse.csr_matrix(
        [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]]
    )
    initial_labels = np.array([1, 0], dtype=np.int8)
    first.partial_fit(initial_matrix, initial_labels)
    checkpoint_path = first.save(tmp_path / "state.npz")

    restored = FTRLProximal.load(checkpoint_path)
    assert np.array_equal(
        first.predict_proba(initial_matrix),
        restored.predict_proba(initial_matrix),
    )
    assert first.samples_seen == restored.samples_seen

    next_matrix = sparse.csr_matrix(
        [[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]]
    )
    next_labels = np.array([0, 1], dtype=np.int8)
    first.partial_fit(next_matrix, next_labels)
    restored.partial_fit(next_matrix, next_labels)

    assert np.array_equal(first.z, restored.z)
    assert np.array_equal(first.n, restored.n)
    assert first.intercept_z == restored.intercept_z
    assert first.intercept_n == restored.intercept_n


def test_checkpoint_rejects_non_finite_state(tmp_path) -> None:
    checkpoint_path = tmp_path / "invalid.npz"
    metadata = {
        "state_version": 1,
        "dimension": 2,
        "alpha": 1.0,
        "beta": 1.0,
        "l1": 0.0,
        "l2": 0.0,
        "fit_intercept": False,
        "probability_clip": 1e-7,
        "state_dtype": "float64",
        "intercept_z": 0.0,
        "intercept_n": 0.0,
        "samples_seen": 0,
        "nonzero_values_seen": 0,
    }
    np.savez(
        checkpoint_path,
        z=np.array([np.nan, 0.0]),
        n=np.zeros(2),
        metadata_json=np.array(json.dumps(metadata)),
    )

    with pytest.raises(ValueError, match="非有限"):
        FTRLProximal.load(checkpoint_path)


def test_dimension_mismatch_is_rejected() -> None:
    model = FTRLProximal(4, 1.0, 1.0, 0.0, 0.0)

    with pytest.raises(ValueError, match="特征维度"):
        model.predict_proba(sparse.csr_matrix((1, 3)))


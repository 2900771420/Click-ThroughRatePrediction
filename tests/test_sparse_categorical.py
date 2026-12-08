import numpy as np
import pandas as pd

from src.features.sparse_categorical import (
    RareCategoryOneHotEncoder,
    StableFeatureHasher,
    sparse_matrix_bytes,
)


def test_one_hot_groups_rare_and_maps_unknown_to_infrequent_bucket() -> None:
    train = pd.DataFrame(
        {
            "site": ["a", "a", "a", "b"],
            "device": ["x", "x", "y", "z"],
        }
    )
    validation = pd.DataFrame(
        {
            "site": ["a", "new"],
            "device": ["x", "new"],
        }
    )
    encoder = RareCategoryOneHotEncoder(
        feature_columns=["site", "device"],
        min_frequency=2,
    ).fit(train)

    matrix = encoder.transform(validation)
    unknowns = encoder.count_unknown_cells(validation)

    assert matrix.shape == (2, 4)
    assert np.allclose(matrix.toarray().sum(axis=1), 2.0)
    assert unknowns == {"site": 1, "device": 1}
    assert sparse_matrix_bytes(matrix) > 0


def test_feature_hashing_is_stable_and_keeps_one_value_per_field() -> None:
    frame = pd.DataFrame(
        {
            "site": ["a", "b", "a"],
            "device": ["x", "y", "z"],
        }
    )
    hasher = StableFeatureHasher(
        feature_columns=["site", "device"],
        n_features=64,
    )

    first = hasher.transform(frame)
    second = hasher.transform(frame.copy())

    assert first.shape == (3, 64)
    assert (first != second).nnz == 0
    assert np.allclose(first.toarray().sum(axis=1), 2.0)


def test_hash_collision_stats_use_field_namespaces() -> None:
    hasher = StableFeatureHasher(
        feature_columns=["site", "device"],
        n_features=8,
    )
    stats = hasher.collision_stats(
        {
            "site": {"same", "a"},
            "device": {"same", "b"},
        }
    )

    assert stats.unique_tokens == 4
    assert 1 <= stats.occupied_buckets <= 4
    assert stats.collision_count == stats.unique_tokens - stats.occupied_buckets
    assert 0.0 <= stats.collision_rate < 1.0

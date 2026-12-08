from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.ftrl_historical import (
    FTRLHistoricalFeatureBuilder,
    HistoricalFeatureSpec,
)
from src.features.historical_clicks import HistoricalClickStore
from src.models.train_ftrl import (
    build_alpha_schedule,
    config_signature,
    estimate_durations,
    load_ftrl_config,
    parse_cross_features,
    prepare_ftrl_features,
    require_training_allowed,
    validate_config,
)


def _config(tmp_path) -> dict:
    return {
        "experiment_id": "TEST-FTRL",
        "input_path": str(tmp_path / "train.csv"),
        "time_split_config": str(tmp_path / "split.yaml"),
        "benchmark_path": str(tmp_path / "benchmark.json"),
        "metrics_path": str(tmp_path / "metrics.json"),
        "checkpoint_path": str(tmp_path / "state.npz"),
        "resume_state_path": str(tmp_path / "resume.json"),
        "validation_prediction_path": str(tmp_path / "predictions.npz"),
        "chunksize": 100,
        "random_seed": 7,
        "train_sample_fraction": 0.1,
        "validation_sample_fraction": 0.01,
        "hash_dimension": 128,
        "benchmark_source_chunks": 2,
        "target_train_rows": 1000,
        "target_validation_rows": 100,
        "target_total_rows": 1100,
        "duration_limit_minutes": 30,
        "estimate_safety_factor": 1.2,
        "checkpoint_interval_batches": 5,
        "checkpoint_allowance_seconds": 10,
        "features": ["hour_of_day", "C1"],
        "ftrl": {
            "alpha": 0.05,
            "beta": 1.0,
            "l1": 1.0,
            "l2": 1.0,
            "fit_intercept": True,
            "probability_clip": 1e-7,
            "state_dtype": "float64",
        },
    }


class _Summary:
    source_rows_processed = 100
    sampled_rows = 10
    read_seconds = 1.0
    filter_seconds = 0.1
    prepare_seconds = 0.2
    hash_seconds = 0.3
    train_seconds = 0.4
    release_seconds = 0.0


def test_duration_estimate_separates_source_and_sample_costs(tmp_path) -> None:
    config = _config(tmp_path)

    estimate = estimate_durations(config, _Summary(), prediction_seconds=0.1)

    assert estimate["estimated_train_seconds"] > 0
    assert estimate["estimated_validation_seconds"] > 0
    assert estimate["estimated_total_seconds"] > 10


def test_duration_estimate_counts_only_remaining_epochs(tmp_path) -> None:
    config = _config(tmp_path)
    config.update(
        {
            "training_epochs": 3,
            "alpha_decay": 0.85,
            "initial_completed_epochs": 1,
            "initial_checkpoint_path": str(tmp_path / "initial.npz"),
            "initial_model_samples_seen": 1000,
        }
    )

    estimate = estimate_durations(config, _Summary(), prediction_seconds=0.1)

    assert estimate["remaining_training_epochs"] == 2
    assert estimate["estimated_train_seconds"] == pytest.approx(
        estimate["estimated_train_seconds_per_epoch"] * 2
    )


def test_alpha_schedule_applies_decay_after_each_complete_epoch(tmp_path) -> None:
    config = _config(tmp_path)
    config["training_epochs"] = 3
    config["alpha_decay"] = 0.85

    assert build_alpha_schedule(config) == pytest.approx(
        [0.05, 0.0425, 0.036125]
    )


def test_config_signature_changes_when_training_fraction_changes(tmp_path) -> None:
    config = _config(tmp_path)
    original = config_signature(config)

    config["train_sample_fraction"] = 0.2

    assert config_signature(config) != original


def test_training_guard_rejects_long_run_without_explicit_flag(tmp_path) -> None:
    config = _config(tmp_path)
    validate_config(config)
    benchmark_path = tmp_path / "benchmark.json"
    benchmark_path.write_text(
        json.dumps(
            {
                "config_signature": config_signature(config),
                "duration_estimate": {
                    "estimated_total_minutes": 45,
                    "exceeds_duration_limit": True,
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="拒绝启动"):
        require_training_allowed(config, allow_long_run=False)

    report = require_training_allowed(config, allow_long_run=True)
    assert report["duration_estimate"]["estimated_total_minutes"] == 45


def test_cross_features_are_part_of_signature_and_model_frame(tmp_path) -> None:
    config = _config(tmp_path)
    original = config_signature(config)
    config["cross_features"] = [
        {"name": "cross_site_c14", "left": "C1", "right": "hour_of_day"}
    ]
    pairs = parse_cross_features(config)

    frame = prepare_ftrl_features(
        pd.DataFrame({"hour_of_day": [1], "C1": [1001]}),
        pairs,
    )

    assert config_signature(config) != original
    assert frame.loc[0, "cross_site_c14"] == "1001\x1f1"


def test_ftrl_config_can_inherit_base_config(tmp_path) -> None:
    base_path = tmp_path / "base.yaml"
    child_path = tmp_path / "child.yaml"
    base_path.write_text("alpha: 1\nftrl:\n  l1: 1\n  l2: 2\n", encoding="utf-8")
    child_path.write_text(
        f"base_config: '{base_path}'\nalpha: 3\nftrl:\n  l1: 4\n",
        encoding="utf-8",
    )

    merged = load_ftrl_config(child_path)

    assert merged == {"alpha": 3, "ftrl": {"l1": 4, "l2": 2}}


def test_historical_features_are_part_of_signature_and_model_frame(tmp_path) -> None:
    config = _config(tmp_path)
    original = config_signature(config)
    config["historical_features"] = {
        "variant": "rolling_frequency",
        "columns": ["C1"],
        "groups": {"identity": ["C1"]},
        "rolling_window_days": 3,
        "smoothing": 500,
        "cold_start_prior": 0.5,
        "store_path": str(tmp_path / "store.joblib"),
        "leakage_audit_path": str(tmp_path / "audit.json"),
    }
    validate_config(config)
    store = HistoricalClickStore(
        feature_columns=["C1"],
        daily_exposures={"C1": {141021: {"a": 2}}},
        daily_clicks={"C1": {141021: {"a": 1}}},
        daily_rows={141021: 2},
        daily_total_clicks={141021: 1},
    )
    builder = FTRLHistoricalFeatureBuilder(
        store,
        HistoricalFeatureSpec(
            variant="rolling_frequency",
            columns=["C1"],
            groups={"identity": ["C1"]},
            rolling_window_days=3,
            smoothing=500,
            cold_start_prior=0.5,
            store_path=Path(tmp_path / "store.joblib"),
            leakage_audit_path=Path(tmp_path / "audit.json"),
        ),
    )

    frame = prepare_ftrl_features(
        pd.DataFrame({"hour_of_day": [1], "C1": ["a"]}),
        [],
        builder,
        np.array([14102200]),
    )

    assert config_signature(config) != original
    assert frame.loc[0, "history__rolling_frequency__identity"] == "r2"


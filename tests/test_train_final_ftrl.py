from __future__ import annotations

import gzip
from pathlib import Path

import pandas as pd
import pytest

from src.models.train_final_ftrl import (
    build_exact_update_resume_state,
    validate_config,
    validate_submission,
)


def make_config(tmp_path: Path) -> dict[str, object]:
    return {
        "experiment_id": "test",
        "base_candidate_config_path": "base.yaml",
        "base_metrics_path": "base.json",
        "base_checkpoint_path": "base.npz",
        "base_resume_state_path": "base-resume.json",
        "input_path": "train.gz",
        "test_path": "test.gz",
        "sample_submission_path": str(tmp_path / "sample.csv.gz"),
        "update_time_split_config": "update.yaml",
        "history_time_split_config": "history.yaml",
        "benchmark_path": "benchmark.json",
        "metrics_path": "metrics.json",
        "prediction_metrics_path": "predictions.json",
        "checkpoint_path": "final.npz",
        "resume_state_path": "final-resume.json",
        "submission_path": str(tmp_path / "submission.csv.gz"),
        "historical_store_path": "history.joblib",
        "historical_state_audit_path": "history.json",
        "historical_store_columns": ["site_id"],
        "chunksize": 4,
        "random_seed": 1,
        "hash_dimension": 16,
        "features": ["hour_of_day", "site_id"],
        "cross_features": [],
        "ftrl": {
            "alpha": 0.1,
            "beta": 1.0,
            "l1": 1.0,
            "l2": 1.0,
            "fit_intercept": True,
            "probability_clip": 1e-7,
            "state_dtype": "float64",
        },
        "base_train_rows": 5,
        "update_train_rows": 3,
        "final_train_rows": 8,
        "test_rows": 3,
        "base_last_hour_code": 14102923,
        "benchmark_source_chunks": 1,
        "benchmark_test_chunks": 1,
        "checkpoint_interval_batches": 1,
        "duration_limit_minutes": 30,
        "estimate_safety_factor": 1.2,
        "checkpoint_allowance_seconds": 1,
        "submission_allowance_seconds": 1,
        "historical_scan_allowance_seconds": 1,
    }


def test_exact_update_resume_uses_model_sample_boundary(tmp_path: Path) -> None:
    input_path = tmp_path / "train.gz"
    input_path.write_bytes(b"content")
    state = build_exact_update_resume_state(make_config(tmp_path), input_path)
    assert state.next_source_row == 5
    assert state.next_chunk_index == 1
    assert state.last_hour_code == 14102923


def test_validate_config_rejects_inconsistent_final_rows(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config["final_train_rows"] = 9
    with pytest.raises(ValueError, match="之和"):
        validate_config(config)


def test_validate_submission_checks_gzip_rows_ids_and_probabilities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample_path = tmp_path / "sample.csv.gz"
    submission_path = tmp_path / "submission.csv.gz"
    with gzip.open(sample_path, "wt", encoding="utf-8") as target:
        pd.DataFrame({"id": ["10", "11", "12"], "click": [0, 0, 0]}).to_csv(
            target, index=False
        )
    with gzip.open(submission_path, "wt", encoding="utf-8") as target:
        pd.DataFrame({"id": ["10", "11", "12"], "click": [0.1, 0.2, 0.3]}).to_csv(
            target, index=False
        )
    config = make_config(tmp_path)
    monkeypatch.setattr(
        "src.models.train_final_ftrl.resolve_project_path",
        lambda value: Path(str(value)),
    )
    audit = validate_submission(config)
    assert audit["passed"] is True
    assert audit["row_count"] == 3
    assert audit["id_order_matches_sample_submission"] is True

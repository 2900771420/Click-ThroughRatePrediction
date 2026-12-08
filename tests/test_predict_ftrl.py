from argparse import Namespace

import pytest

from src.models.predict_ftrl import build_prediction_config


def test_build_prediction_config_preserves_model_fields() -> None:
    config = {
        "features": ["hour_of_day", "site_id"],
        "hash_dimension": 1024,
        "chunksize": 250000,
    }
    args = Namespace(
        test_path="data/raw/test.gz",
        sample_submission_path="data/raw/sampleSubmission.gz",
        output="data/processed/output.csv.gz",
        test_rows=4_577_464,
    )

    result = build_prediction_config(config, args)

    assert result["hash_dimension"] == 1024
    assert result["test_rows"] == 4_577_464
    assert result["submission_path"] == "data/processed/output.csv.gz"


def test_build_prediction_config_rejects_invalid_row_count() -> None:
    config = {
        "features": ["site_id"],
        "hash_dimension": 1024,
        "chunksize": 250000,
    }
    args = Namespace(
        test_path="data/raw/test.gz",
        sample_submission_path="data/raw/sampleSubmission.gz",
        output="data/processed/output.csv.gz",
        test_rows=0,
    )

    with pytest.raises(ValueError, match="test_rows"):
        build_prediction_config(config, args)

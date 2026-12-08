from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.core.project import TimeSplitBoundaries
from src.data.streaming_batches import (
    StreamingBatchReader,
    estimate_stream_duration_seconds,
)


def _write_tiny_data(path) -> None:
    pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6, 7, 8],
            "click": [0, 1, 0, 1, 1, 0, 1, 0],
            "hour": [
                14102023,
                14102100,
                14102101,
                14102102,
                14102103,
                14102200,
                14102201,
                14102300,
            ],
            "C1": [1001, 1002, 1001, 1003, 1002, 1004, 1001, 1005],
        }
    ).to_csv(path, index=False)


def _boundaries() -> TimeSplitBoundaries:
    return TimeSplitBoundaries(
        train_start_code=14102100,
        train_end_code=14102200,
        validation_start_code=14102200,
        validation_end_code=14102300,
    )


def test_streaming_reader_yields_only_requested_split_in_source_order(tmp_path) -> None:
    input_path = tmp_path / "tiny.csv"
    _write_tiny_data(input_path)
    batches = []

    reader = StreamingBatchReader(
        input_path=input_path,
        chunksize=3,
        boundaries=_boundaries(),
        feature_columns=["hour_of_day", "C1"],
        split="train",
    )
    with reader:
        for batch in reader:
            batches.append(
                (
                    batch.features.copy(),
                    batch.labels.copy(),
                    batch.hour_codes.copy(),
                )
            )

    hours = np.concatenate([part[2] for part in batches])
    labels = np.concatenate([part[1] for part in batches])
    assert hours.tolist() == [14102100, 14102101, 14102102, 14102103]
    assert labels.tolist() == [1, 0, 1, 1]
    assert pd.concat([part[0] for part in batches])["hour_of_day"].tolist() == [
        0,
        1,
        2,
        3,
    ]
    assert reader.summary.sampled_rows == 4
    assert reader.summary.yielded_batches == 2
    assert reader.summary.stopped_at_split_end is True
    assert reader.summary.max_prepared_batch_bytes > 0
    assert reader.summary.peak_rss_bytes >= reader.summary.start_rss_bytes


def test_streaming_reader_resumes_after_completed_source_chunk(tmp_path) -> None:
    input_path = tmp_path / "tiny.csv"
    _write_tiny_data(input_path)

    first_reader = StreamingBatchReader(
        input_path=input_path,
        chunksize=3,
        boundaries=_boundaries(),
        feature_columns=["hour_of_day", "C1"],
        split="train",
        max_source_chunks=1,
    )
    first_hours = []
    with first_reader:
        for batch in first_reader:
            first_hours.extend(batch.hour_codes.tolist())
    resume_state = first_reader.summary.last_resume_state
    assert resume_state is not None
    assert resume_state.next_source_row == 3

    resumed_reader = StreamingBatchReader(
        input_path=input_path,
        chunksize=3,
        boundaries=_boundaries(),
        feature_columns=["hour_of_day", "C1"],
        split="train",
        resume_state=resume_state,
    )
    resumed_hours = []
    with resumed_reader:
        for batch in resumed_reader:
            resumed_hours.extend(batch.hour_codes.tolist())

    assert first_hours + resumed_hours == [
        14102100,
        14102101,
        14102102,
        14102103,
    ]
    assert resumed_reader.summary.source_rows_skipped_for_resume == 3


def test_streaming_reader_optionally_preserves_identifiers(tmp_path) -> None:
    input_path = tmp_path / "tiny.csv"
    _write_tiny_data(input_path)
    reader = StreamingBatchReader(
        input_path=input_path,
        chunksize=3,
        boundaries=_boundaries(),
        feature_columns=["hour_of_day", "C1"],
        split="validation",
        include_identifiers=True,
    )
    identifiers = []

    with reader:
        for batch in reader:
            assert batch.identifiers is not None
            identifiers.extend(batch.identifiers.tolist())

    assert identifiers == [6, 7]


def test_batch_release_clears_large_objects_and_records_stage_metrics(tmp_path) -> None:
    input_path = tmp_path / "tiny.csv"
    _write_tiny_data(input_path)
    reader = StreamingBatchReader(
        input_path=input_path,
        chunksize=3,
        boundaries=_boundaries(),
        feature_columns=["hour_of_day", "C1"],
        split="train",
        max_source_chunks=1,
    )

    with reader:
        for batch in reader:
            batch.metrics.record_hash(seconds=0.25, matrix_bytes=4096)
            batch.metrics.record_train(seconds=0.5)
            batch.release()
            assert batch.released is True
            assert batch.features.empty
            assert batch.labels.size == 0

    assert reader.summary.hash_seconds == pytest.approx(0.25)
    assert reader.summary.train_seconds == pytest.approx(0.5)
    assert reader.summary.max_hash_matrix_bytes == 4096


def test_streaming_reader_rejects_unsorted_time_codes(tmp_path) -> None:
    input_path = tmp_path / "unsorted.csv"
    pd.DataFrame(
        {
            "id": [1, 2, 3],
            "click": [0, 1, 0],
            "hour": [14102100, 14102102, 14102101],
            "C1": [1001, 1002, 1003],
        }
    ).to_csv(input_path, index=False)
    reader = StreamingBatchReader(
        input_path=input_path,
        chunksize=3,
        boundaries=_boundaries(),
        feature_columns=["hour_of_day", "C1"],
    )

    with pytest.raises(ValueError, match="未按时间排序"):
        with reader:
            list(reader)


def test_duration_estimate_scales_rows_passes_and_safety_factor() -> None:
    estimated = estimate_stream_duration_seconds(
        observed_rows=1000,
        observed_seconds=2,
        target_rows=10_000,
        passes=2,
        safety_factor=1.25,
    )

    assert estimated == pytest.approx(50.0)


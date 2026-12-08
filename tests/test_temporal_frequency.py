import numpy as np
import pandas as pd

from src.features.temporal_frequency import (
    TemporalFrequencyStore,
    build_time_features,
)


def test_frequency_features_exclude_current_and_future_days() -> None:
    store = TemporalFrequencyStore(
        frequency_columns=["site_id"],
        daily_counts={
            "site_id": {
                141021: {"a": 2, "b": 1},
                141022: {"a": 5, "c": 3},
                141023: {"a": 7, "b": 4},
            }
        },
        daily_rows={141021: 3, 141022: 8, 141023: 11},
    )
    frame = pd.DataFrame({"site_id": ["a", "b", "c"]})
    hours = np.array([14102200, 14102300, 14102400], dtype=np.int64)

    expanding = store.transform(frame, hours, window_days=None)
    rolling = store.transform(frame, hours, window_days=1)

    assert np.allclose(
        expanding.iloc[:, 0].to_numpy(),
        np.log1p([2, 1, 3]),
    )
    assert np.allclose(
        rolling.iloc[:, 0].to_numpy(),
        np.log1p([2, 0, 0]),
    )
    assert store.source_days(141022, None) == [141021]
    assert store.source_days(141023, None) == [141021, 141022]
    assert store.source_days(141023, 1) == [141022]


def test_time_features_use_calendar_weekday_and_fixed_peak_hours() -> None:
    hours = np.array(
        [14102508, 14102612, 14102718],
        dtype=np.int64,
    )

    features = build_time_features(hours, peak_hours=[8, 18])

    assert features["day_of_week"].tolist() == [5, 6, 0]
    assert features["is_weekend"].tolist() == [1, 1, 0]
    assert features["is_peak_hour"].tolist() == [1, 0, 1]

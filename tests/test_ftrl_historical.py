from pathlib import Path

import numpy as np
import pandas as pd

from src.features.ftrl_historical import (
    FTRLHistoricalFeatureBuilder,
    HistoricalFeatureSpec,
    count_log2_buckets,
    create_ftrl_historical_leakage_audit,
)
from src.features.historical_clicks import HistoricalClickStore


def build_store() -> HistoricalClickStore:
    return HistoricalClickStore(
        feature_columns=["site_id"],
        daily_exposures={
            "site_id": {
                141021: {"a": 8},
                141022: {"a": 4, "b": 4},
                141023: {"a": 8},
            }
        },
        daily_clicks={
            "site_id": {
                141021: {"a": 2},
                141022: {"a": 1, "b": 1},
                141023: {"a": 4},
            }
        },
        daily_rows={141021: 8, 141022: 8, 141023: 8},
        daily_total_clicks={141021: 2, 141022: 2, 141023: 4},
    )


def spec(variant: str) -> HistoricalFeatureSpec:
    return HistoricalFeatureSpec(
        variant=variant,
        columns=["site_id"],
        groups={"site": ["site_id"]},
        rolling_window_days=2,
        smoothing=10,
        cold_start_prior=0.5,
        store_path=Path("unused.joblib"),
        leakage_audit_path=Path("unused.json"),
    )


def test_count_log2_buckets_keep_zero_separate() -> None:
    values = np.array([0, 1, 2, 3, 4, 7, 8])

    assert count_log2_buckets(values).tolist() == [0, 1, 2, 2, 3, 3, 4]


def test_history_variants_keep_one_feature_per_source_column() -> None:
    frame = pd.DataFrame({"site_id": ["a"]})
    hours = np.array([14102308])

    rolling = FTRLHistoricalFeatureBuilder(
        build_store(), spec("rolling_frequency")
    ).transform(frame, hours)
    counts = FTRLHistoricalFeatureBuilder(
        build_store(), spec("cumulative_counts")
    ).transform(frame, hours)
    ctr = FTRLHistoricalFeatureBuilder(
        build_store(), spec("historical_ctr")
    ).transform(frame, hours)

    assert rolling.iloc[0, 0] == "r4"
    assert counts.iloc[0, 0] == "r4|e4|c2"
    assert ctr.iloc[0, 0].startswith("r4|e4|c2|t")
    assert rolling.shape == counts.shape == ctr.shape == (1, 1)


def test_first_day_and_unknown_category_use_stable_fallback() -> None:
    builder = FTRLHistoricalFeatureBuilder(
        build_store(), spec("historical_ctr")
    )

    first_day = builder.transform(
        pd.DataFrame({"site_id": ["unknown"]}),
        np.array([14102100]),
    )
    later_unknown = builder.transform(
        pd.DataFrame({"site_id": ["unknown"]}),
        np.array([14102300]),
    )

    assert first_day.iloc[0, 0] == "r0|e0|c0|t50"
    assert later_unknown.iloc[0, 0] == "r0|e0|c0|t25"


def test_leakage_audit_checks_dates_and_daily_totals() -> None:
    audit = create_ftrl_historical_leakage_audit(
        build_store(),
        validation_day=141024,
        rolling_window_days=2,
        cold_start_prior=0.5,
    )

    assert audit["passed"] is True
    assert audit["checks"]["first_training_day_is_cold_start"]["passed"] is True
    assert audit["checks"]["validation_uses_only_training_days"]["passed"] is True

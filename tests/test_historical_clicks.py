import numpy as np
import pandas as pd

from src.features.historical_clicks import HistoricalClickStore


def build_store() -> HistoricalClickStore:
    return HistoricalClickStore(
        feature_columns=["site_id"],
        daily_exposures={
            "site_id": {
                141021: {"a": 10},
                141022: {"a": 100, "b": 10},
                141023: {"a": 1000},
            }
        },
        daily_clicks={
            "site_id": {
                141021: {"a": 2},
                141022: {"a": 90, "b": 5},
                141023: {"a": 1000},
            }
        },
        daily_rows={141021: 10, 141022: 110, 141023: 1000},
        daily_total_clicks={141021: 2, 141022: 95, 141023: 1000},
    )


def test_historical_ctr_excludes_current_and_future_days() -> None:
    store = build_store()
    result = store.transform(
        pd.DataFrame({"site_id": ["a"]}),
        np.array([14102212]),
        smoothing=10,
    )

    # 目标日 141022 只能看到 141021 的 10 次曝光和 2 次点击
    assert np.isclose(result.loc[0, "hist_ctr_alpha_10__site_id"], 0.2)
    assert store.source_days(141022, None) == [141021]


def test_historical_ctr_uses_fixed_prior_on_first_day() -> None:
    store = build_store()
    result = store.transform(
        pd.DataFrame({"site_id": ["unseen"]}),
        np.array([14102100]),
        smoothing=100,
        cold_start_prior=0.5,
    )

    assert result.loc[0, "hist_ctr_alpha_100__site_id"] == 0.5
    assert store.source_days(141021, None) == []


def test_historical_ctr_rolling_window_uses_only_latest_prior_day() -> None:
    store = build_store()
    result = store.transform(
        pd.DataFrame({"site_id": ["a"]}),
        np.array([14102308]),
        smoothing=10,
        window_days=1,
    )

    # 只使用 141022 当日的 100 次曝光和 90 次点击
    expected_prior = 95 / 110
    expected = (90 + 10 * expected_prior) / 110
    assert np.isclose(result.loc[0, "hist_ctr_alpha_10__site_id"], expected)
    assert store.source_days(141023, 1) == [141022]


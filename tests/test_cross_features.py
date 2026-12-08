import pandas as pd
import pytest

from src.features.cross_features import (
    CrossFeatureBuilder,
    RARE_CROSS_VALUE,
    build_raw_hashed_crosses,
)


def test_cross_feature_builder_groups_rare_and_unseen_values() -> None:
    train = pd.DataFrame(
        {
            "device_model": ["d1", "d1", "d2", "d3"],
            "app_id": ["a1", "a1", "a2", "a3"],
            "hour_of_day": [8, 8, 9, 10],
        }
    )
    builder = CrossFeatureBuilder(
        groups={
            "device_app": [("device_model", "app_id")],
            "hour_media": [("hour_of_day", "app_id")],
        },
        min_frequency=2,
    ).fit(train)

    transformed = builder.transform(
        pd.DataFrame(
            {
                "device_model": ["d1", "new"],
                "app_id": ["a1", "new"],
                "hour_of_day": [8, 7],
            }
        )
    )

    assert transformed.loc[0, "cross__device_model__app_id"] != RARE_CROSS_VALUE
    assert transformed.loc[1, "cross__device_model__app_id"] == RARE_CROSS_VALUE
    assert transformed.loc[1, "cross__hour_of_day__app_id"] == RARE_CROSS_VALUE


def test_cross_feature_builder_returns_only_requested_group() -> None:
    frame = pd.DataFrame({"a": ["1", "1"], "b": ["2", "2"], "c": ["3", "3"]})
    builder = CrossFeatureBuilder(
        groups={"first": [("a", "b")], "second": [("a", "c")]},
        min_frequency=2,
    ).fit(frame)

    transformed = builder.transform(frame, ["second"])

    assert list(transformed.columns) == ["cross__a__c"]
    with pytest.raises(ValueError, match="未知交叉特征组"):
        builder.transform(frame, ["missing"])


def test_raw_hashed_crosses_preserve_rows_without_frequency_fit() -> None:
    frame = pd.DataFrame(
        {
            "site_id": ["s1", "s2"],
            "C14": [100, 200],
            "hour_of_day": [1, 2],
        }
    )

    result = build_raw_hashed_crosses(
        frame,
        [
            ("cross_site_c14", "site_id", "C14"),
            ("cross_hour_site", "hour_of_day", "site_id"),
        ],
    )

    assert result.to_dict(orient="list") == {
        "cross_site_c14": ["s1\x1f100", "s2\x1f200"],
        "cross_hour_site": ["1\x1fs1", "2\x1fs2"],
    }


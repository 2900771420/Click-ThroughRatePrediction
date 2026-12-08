from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.core.project import TARGET_COLUMN, TIME_COLUMN, TimeSplitBoundaries
from src.features.sparse_categorical import normalize_categorical_frame
from src.features.temporal_frequency import TemporalFrequencyStore, extract_day_codes


@dataclass
class HistoricalClickStore:
    """按训练日保存曝光和点击并生成严格依赖过去的平滑点击率"""

    feature_columns: list[str]
    daily_exposures: dict[str, dict[int, dict[str, int]]]
    daily_clicks: dict[str, dict[int, dict[str, int]]]
    daily_rows: dict[int, int]
    daily_total_clicks: dict[int, int]
    _lookup_cache: dict[
        tuple[str, int, int | None],
        tuple[dict[str, int], dict[str, int]],
    ] = field(default_factory=dict, init=False, repr=False)

    def source_days(self, target_day: int, window_days: int | None) -> list[int]:
        if window_days is not None and window_days <= 0:
            raise ValueError("window_days 必须大于零")
        days = sorted(day for day in self.daily_rows if day < int(target_day))
        if window_days is not None:
            days = days[-window_days:]
        return days

    def historical_prior(
        self,
        target_day: int,
        window_days: int | None,
        cold_start_prior: float,
    ) -> float:
        if not 0 < cold_start_prior < 1:
            raise ValueError("cold_start_prior 必须位于零到一之间")
        days = self.source_days(target_day, window_days)
        rows = sum(self.daily_rows[day] for day in days)
        if rows == 0:
            return float(cold_start_prior)
        clicks = sum(self.daily_total_clicks[day] for day in days)
        return float(clicks / rows)

    def lookup_stats(
        self,
        column: str,
        target_day: int,
        window_days: int | None,
    ) -> tuple[dict[str, int], dict[str, int]]:
        if column not in self.feature_columns:
            raise ValueError(f"未配置历史点击字段 {column}")
        key = (column, int(target_day), window_days)
        if key in self._lookup_cache:
            return self._lookup_cache[key]
        exposures: dict[str, int] = {}
        clicks: dict[str, int] = {}
        for day in self.source_days(target_day, window_days):
            for value, count in self.daily_exposures[column].get(day, {}).items():
                exposures[value] = exposures.get(value, 0) + count
            for value, count in self.daily_clicks[column].get(day, {}).items():
                clicks[value] = clicks.get(value, 0) + count
        self._lookup_cache[key] = (exposures, clicks)
        return exposures, clicks

    # 功能 生成只使用更早日期标签的平滑历史点击率
    # 参数 frame 样本类别特征
    # 参数 hour_codes 样本小时编码
    # 参数 smoothing 平滑强度
    # 参数 window_days 历史窗口 空值表示全部更早日期
    # 参数 cold_start_prior 无历史日时使用的固定先验
    # 返回 pd.DataFrame 每个字段的历史平滑点击率
    def transform(
        self,
        frame: pd.DataFrame,
        hour_codes: np.ndarray,
        smoothing: float,
        window_days: int | None = None,
        cold_start_prior: float = 0.5,
    ) -> pd.DataFrame:
        if smoothing <= 0:
            raise ValueError("smoothing 必须大于零")
        if len(frame) != len(hour_codes):
            raise ValueError("历史点击特征输入行数与时间编码数量不一致")
        normalized = normalize_categorical_frame(
            frame, self.feature_columns
        ).reset_index(drop=True)
        days = extract_day_codes(hour_codes)
        alpha_name = str(float(smoothing)).rstrip("0").rstrip(".").replace(".", "p")
        result = pd.DataFrame(index=np.arange(len(frame)))
        for column in self.feature_columns:
            values = np.empty(len(frame), dtype=np.float32)
            for target_day in np.unique(days):
                mask = days == target_day
                prior = self.historical_prior(
                    int(target_day), window_days, cold_start_prior
                )
                exposures, clicks = self.lookup_stats(
                    column, int(target_day), window_days
                )
                exposure_values = normalized.loc[mask, column].map(exposures).fillna(0)
                click_values = normalized.loc[mask, column].map(clicks).fillna(0)
                smoothed = (
                    click_values.to_numpy(dtype=np.float64, copy=False)
                    + smoothing * prior
                ) / (
                    exposure_values.to_numpy(dtype=np.float64, copy=False)
                    + smoothing
                )
                values[mask] = smoothed.astype(np.float32, copy=False)
            result[f"hist_ctr_alpha_{alpha_name}__{column}"] = values
        return result

    def to_frequency_store(self) -> TemporalFrequencyStore:
        return TemporalFrequencyStore(
            frequency_columns=list(self.feature_columns),
            daily_counts=self.daily_exposures,
            daily_rows=self.daily_rows,
        )

    def summary(self) -> dict[str, object]:
        return {
            "days": sorted(self.daily_rows),
            "daily_rows": dict(sorted(self.daily_rows.items())),
            "daily_total_clicks": dict(sorted(self.daily_total_clicks.items())),
            "category_entries_by_feature": {
                column: sum(
                    len(values)
                    for values in self.daily_exposures[column].values()
                )
                for column in self.feature_columns
            },
        }


# 功能 扫描训练窗口并按自然日累计类别曝光和点击
# 参数 input_path 原始数据路径
# 参数 chunksize 分块行数
# 参数 boundaries 统一时间边界
# 参数 feature_columns 历史统计字段
# 返回 tuple 历史点击存储和扫描耗时
def build_historical_click_store(
    input_path: Path,
    chunksize: int,
    boundaries: TimeSplitBoundaries,
    feature_columns: list[str],
) -> tuple[HistoricalClickStore, float]:
    if not feature_columns:
        raise ValueError("feature_columns 不能为空")
    if len(feature_columns) != len(set(feature_columns)):
        raise ValueError("feature_columns 包含重复字段")
    daily_exposures = {column: {} for column in feature_columns}
    daily_clicks = {column: {} for column in feature_columns}
    daily_rows: dict[int, int] = {}
    daily_total_clicks: dict[int, int] = {}
    processed_rows = 0
    started_at = time.perf_counter()
    reader = pd.read_csv(
        input_path,
        usecols=[TIME_COLUMN, TARGET_COLUMN, *feature_columns],
        chunksize=chunksize,
        compression="infer",
        low_memory=False,
    )
    for chunk_index, chunk in enumerate(reader):
        hours = chunk[TIME_COLUMN].to_numpy(dtype=np.int64, copy=False)
        train_mask = (
            (hours >= boundaries.train_start_code)
            & (hours < boundaries.train_end_code)
        )
        train_chunk = chunk.loc[train_mask]
        if not train_chunk.empty:
            days = extract_day_codes(
                train_chunk[TIME_COLUMN].to_numpy(dtype=np.int64, copy=False)
            )
            labels = train_chunk[TARGET_COLUMN].to_numpy(dtype=np.int8, copy=False)
            normalized = normalize_categorical_frame(
                train_chunk, feature_columns
            ).reset_index(drop=True)
            for day in np.unique(days):
                day_mask = days == day
                day_code = int(day)
                day_labels = labels[day_mask]
                daily_rows[day_code] = daily_rows.get(day_code, 0) + int(day_mask.sum())
                daily_total_clicks[day_code] = (
                    daily_total_clicks.get(day_code, 0) + int(day_labels.sum())
                )
                for column in feature_columns:
                    day_values = normalized.loc[day_mask, column]
                    exposures = day_values.value_counts()
                    clicks = day_values.loc[day_labels == 1].value_counts()
                    exposure_target = daily_exposures[column].setdefault(day_code, {})
                    click_target = daily_clicks[column].setdefault(day_code, {})
                    for value, count in exposures.items():
                        key = str(value)
                        exposure_target[key] = exposure_target.get(key, 0) + int(count)
                    for value, count in clicks.items():
                        key = str(value)
                        click_target[key] = click_target.get(key, 0) + int(count)
        processed_rows += len(chunk)
        if chunk_index == 0 or (chunk_index + 1) % 20 == 0:
            print(
                f"历史统计扫描 已处理 {processed_rows:,} 行 "
                f"已累计 {len(daily_rows)} 个训练日 "
                f"耗时 {time.perf_counter() - started_at:.1f} 秒",
                flush=True,
            )
    if not daily_rows:
        raise ValueError("训练窗口没有可统计的历史点击数据")
    return HistoricalClickStore(
        feature_columns=list(feature_columns),
        daily_exposures=daily_exposures,
        daily_clicks=daily_clicks,
        daily_rows=daily_rows,
        daily_total_clicks=daily_total_clicks,
    ), time.perf_counter() - started_at


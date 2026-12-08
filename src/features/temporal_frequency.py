from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.core.project import TIME_COLUMN, TimeSplitBoundaries
from src.features.sparse_categorical import normalize_categorical_frame


TIME_FEATURE_COLUMNS = ["day_of_week", "is_weekend", "is_peak_hour"]


# 功能 将 Avazu 小时编码转换为日期编码
# 参数 hour_codes yymmddHH 小时编码数组
# 返回 np.ndarray yymmdd 日期编码数组
def extract_day_codes(hour_codes: np.ndarray) -> np.ndarray:
    return np.asarray(hour_codes, dtype=np.int64) // 100


# 功能 从小时编码构造固定规则时间特征
# 参数 hour_codes yymmddHH 小时编码数组
# 参数 peak_hours 业务预设高峰小时集合
# 返回 pd.DataFrame 星期 周末和高峰标记
def build_time_features(
    hour_codes: np.ndarray,
    peak_hours: list[int],
) -> pd.DataFrame:
    codes = np.asarray(hour_codes, dtype=np.int64)
    if any(hour < 0 or hour > 23 for hour in peak_hours):
        raise ValueError("peak_hours 必须位于零到二十三之间")
    day_codes = extract_day_codes(codes)
    weekday_lookup = {
        int(day): datetime.strptime(str(int(day)), "%y%m%d").weekday()
        for day in np.unique(day_codes)
    }
    weekdays = np.array(
        [weekday_lookup[int(day)] for day in day_codes],
        dtype=np.int8,
    )
    hours = (codes % 100).astype(np.int8, copy=False)
    return pd.DataFrame(
        {
            "day_of_week": weekdays,
            "is_weekend": (weekdays >= 5).astype(np.int8),
            "is_peak_hour": np.isin(hours, peak_hours).astype(np.int8),
        }
    )


@dataclass
class TemporalFrequencyStore:
    """按训练日保存类别曝光次数并生成只依赖过去的频次特征"""

    frequency_columns: list[str]
    daily_counts: dict[str, dict[int, dict[str, int]]]
    daily_rows: dict[int, int]
    _lookup_cache: dict[tuple[str, int, int | None], dict[str, int]] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )

    # 功能 返回目标日期之前允许参与统计的训练日
    # 参数 target_day 目标样本日期编码
    # 参数 window_days 最近训练日数量 空值表示全部历史
    # 返回 list 严格早于目标日期的来源日
    def source_days(
        self,
        target_day: int,
        window_days: int | None,
    ) -> list[int]:
        if window_days is not None and window_days <= 0:
            raise ValueError("window_days 必须大于零")
        days = sorted(day for day in self.daily_rows if day < target_day)
        if window_days is not None:
            days = days[-window_days:]
        return days

    # 功能 合并目标日期可用历史日的类别次数
    # 参数 column 类别字段
    # 参数 target_day 目标样本日期编码
    # 参数 window_days 最近训练日数量 空值表示全部历史
    # 返回 dict 类别值到历史曝光次数
    def lookup_counts(
        self,
        column: str,
        target_day: int,
        window_days: int | None,
    ) -> dict[str, int]:
        if column not in self.frequency_columns:
            raise ValueError(f"未配置频次字段 {column}")
        cache_key = (column, int(target_day), window_days)
        if cache_key in self._lookup_cache:
            return self._lookup_cache[cache_key]

        combined: dict[str, int] = {}
        for source_day in self.source_days(int(target_day), window_days):
            for value, count in self.daily_counts[column].get(
                source_day,
                {},
            ).items():
                combined[value] = combined.get(value, 0) + count
        self._lookup_cache[cache_key] = combined
        return combined

    # 功能 为样本生成严格早于样本日期的对数频次特征
    # 参数 frame 样本类别特征表
    # 参数 hour_codes 样本原始小时编码
    # 参数 window_days 最近训练日数量 空值表示全部历史
    # 返回 pd.DataFrame 每个配置字段的 log1p 历史次数
    def transform(
        self,
        frame: pd.DataFrame,
        hour_codes: np.ndarray,
        window_days: int | None,
    ) -> pd.DataFrame:
        if len(frame) != len(hour_codes):
            raise ValueError("频次特征输入行数与时间编码数量不一致")
        normalized = normalize_categorical_frame(
            frame,
            self.frequency_columns,
        ).reset_index(drop=True)
        day_codes = extract_day_codes(hour_codes)
        prefix = (
            "freq_all_history"
            if window_days is None
            else f"freq_last_{window_days}_days"
        )
        result = pd.DataFrame(index=np.arange(len(frame)))

        for column in self.frequency_columns:
            counts = np.zeros(len(frame), dtype=np.float32)
            for target_day in np.unique(day_codes):
                mask = day_codes == target_day
                lookup = self.lookup_counts(
                    column=column,
                    target_day=int(target_day),
                    window_days=window_days,
                )
                mapped = normalized.loc[mask, column].map(lookup).fillna(0)
                counts[mask] = mapped.to_numpy(dtype=np.float32, copy=False)
            result[f"{prefix}__{column}"] = np.log1p(counts).astype(
                np.float32,
                copy=False,
            )
        return result

    # 功能 返回频次存储的规模信息
    # 参数 无
    # 返回 dict 日期 行数和类别条目统计
    def summary(self) -> dict[str, object]:
        return {
            "days": sorted(self.daily_rows),
            "daily_rows": dict(sorted(self.daily_rows.items())),
            "category_entries_by_feature": {
                column: sum(
                    len(counts)
                    for counts in self.daily_counts[column].values()
                )
                for column in self.frequency_columns
            },
        }


# 功能 扫描完整训练窗口并按日期累计类别曝光次数
# 参数 input_path 原始训练数据路径
# 参数 chunksize 单个读取块行数
# 参数 boundaries 训练和验证时间边界
# 参数 frequency_columns 需要统计曝光次数的类别字段
# 返回 tuple 频次存储和扫描耗时
def build_daily_frequency_store(
    input_path: Path,
    chunksize: int,
    boundaries: TimeSplitBoundaries,
    frequency_columns: list[str],
) -> tuple[TemporalFrequencyStore, float]:
    if not frequency_columns:
        raise ValueError("frequency_columns 不能为空")
    if len(frequency_columns) != len(set(frequency_columns)):
        raise ValueError("frequency_columns 包含重复字段")

    daily_counts: dict[str, dict[int, dict[str, int]]] = {
        column: {}
        for column in frequency_columns
    }
    daily_rows: dict[int, int] = {}
    processed_rows = 0
    started_at = time.perf_counter()
    reader = pd.read_csv(
        input_path,
        usecols=[TIME_COLUMN, *frequency_columns],
        chunksize=chunksize,
        compression="infer",
        low_memory=False,
    )

    for chunk_index, chunk in enumerate(reader):
        hour_codes = chunk[TIME_COLUMN].to_numpy(dtype=np.int64, copy=False)
        train_mask = (
            (hour_codes >= boundaries.train_start_code)
            & (hour_codes < boundaries.train_end_code)
        )
        train_chunk = chunk.loc[train_mask]
        if not train_chunk.empty:
            train_days = extract_day_codes(
                train_chunk[TIME_COLUMN].to_numpy(dtype=np.int64, copy=False)
            )
            normalized = normalize_categorical_frame(
                train_chunk,
                frequency_columns,
            ).reset_index(drop=True)
            for day in np.unique(train_days):
                day_mask = train_days == day
                day_code = int(day)
                daily_rows[day_code] = daily_rows.get(day_code, 0) + int(
                    day_mask.sum()
                )
                for column in frequency_columns:
                    value_counts = normalized.loc[day_mask, column].value_counts()
                    target = daily_counts[column].setdefault(day_code, {})
                    for value, count in value_counts.items():
                        key = str(value)
                        target[key] = target.get(key, 0) + int(count)

        processed_rows += len(chunk)
        if chunk_index == 0 or (chunk_index + 1) % 20 == 0:
            elapsed = time.perf_counter() - started_at
            print(
                f"频次扫描 已处理 {processed_rows:,} 行 "
                f"已累计 {len(daily_rows)} 个训练日 耗时 {elapsed:.1f} 秒",
                flush=True,
            )

    if not daily_rows:
        raise ValueError("训练窗口没有可统计的频次数据")
    store = TemporalFrequencyStore(
        frequency_columns=list(frequency_columns),
        daily_counts=daily_counts,
        daily_rows=daily_rows,
    )
    return store, time.perf_counter() - started_at


from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.core.project import TimeSplitBoundaries
from src.features.historical_clicks import (
    HistoricalClickStore,
    build_historical_click_store,
)
from src.features.sparse_categorical import normalize_categorical_frame
from src.features.temporal_frequency import extract_day_codes


ALLOWED_VARIANTS = {
    "rolling_frequency",
    "cumulative_counts",
    "historical_ctr",
}


@dataclass(frozen=True)
class HistoricalFeatureSpec:
    """FTRL 历史统计类别桶配置"""

    variant: str
    columns: list[str]
    groups: dict[str, list[str]]
    rolling_window_days: int
    smoothing: float
    cold_start_prior: float
    store_path: Path
    leakage_audit_path: Path

    def output_columns(self) -> list[str]:
        return [f"history__{self.variant}__{group}" for group in self.groups]


# 功能 解析并校验 FTRL 历史统计配置
# 参数 config 合并后的 FTRL 配置
# 参数 project_root 项目根目录
# 返回 HistoricalFeatureSpec 或空值
def parse_historical_feature_spec(
    config: dict[str, Any],
    project_root: Path,
) -> HistoricalFeatureSpec | None:
    raw = config.get("historical_features")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("historical_features 必须是字典")
    required = {
        "variant",
        "columns",
        "groups",
        "rolling_window_days",
        "smoothing",
        "cold_start_prior",
        "store_path",
        "leakage_audit_path",
    }
    missing = sorted(required - set(raw))
    if missing:
        raise ValueError(f"historical_features 缺少字段 {missing}")
    variant = str(raw["variant"])
    if variant not in ALLOWED_VARIANTS:
        raise ValueError(f"未知历史统计版本 {variant}")
    columns = [str(value) for value in raw["columns"]]
    if not columns or len(columns) != len(set(columns)):
        raise ValueError("历史统计字段不能为空或重复")
    raw_groups = raw["groups"]
    if not isinstance(raw_groups, dict) or not raw_groups:
        raise ValueError("历史统计 groups 必须是非空字典")
    groups = {
        str(group): [str(column) for column in group_columns]
        for group, group_columns in raw_groups.items()
    }
    grouped_columns = [
        column
        for group_columns in groups.values()
        for column in group_columns
    ]
    if (
        any(not group or not group_columns for group, group_columns in groups.items())
        or len(grouped_columns) != len(set(grouped_columns))
        or set(grouped_columns) != set(columns)
    ):
        raise ValueError("历史统计 groups 必须无重复且完整覆盖 columns")
    rolling_window_days = int(raw["rolling_window_days"])
    if rolling_window_days <= 0:
        raise ValueError("rolling_window_days 必须大于零")
    smoothing = float(raw["smoothing"])
    if smoothing <= 0:
        raise ValueError("smoothing 必须大于零")
    cold_start_prior = float(raw["cold_start_prior"])
    if not 0 < cold_start_prior < 1:
        raise ValueError("cold_start_prior 必须位于零到一之间")

    def resolve(value: object) -> Path:
        path = Path(str(value))
        return path if path.is_absolute() else project_root / path

    return HistoricalFeatureSpec(
        variant=variant,
        columns=columns,
        groups=groups,
        rolling_window_days=rolling_window_days,
        smoothing=smoothing,
        cold_start_prior=cold_start_prior,
        store_path=resolve(raw["store_path"]),
        leakage_audit_path=resolve(raw["leakage_audit_path"]),
    )


# 功能 将非负计数转换为稳定的二进制对数桶
# 参数 values 非负整数计数
# 返回 np.ndarray 零单独成桶 其余按 log2 分桶
def count_log2_buckets(values: np.ndarray) -> np.ndarray:
    counts = np.asarray(values, dtype=np.int64)
    if counts.ndim != 1:
        raise ValueError("计数必须是一维数组")
    if np.any(counts < 0):
        raise ValueError("计数不能为负数")
    buckets = np.zeros(len(counts), dtype=np.int16)
    positive = counts > 0
    buckets[positive] = (
        np.floor(np.log2(counts[positive])).astype(np.int16) + 1
    )
    return buckets


class FTRLHistoricalFeatureBuilder:
    """把严格历史统计编码为固定数量的类别桶"""

    def __init__(
        self,
        store: HistoricalClickStore,
        spec: HistoricalFeatureSpec,
    ) -> None:
        if store.feature_columns != spec.columns:
            raise ValueError("历史存储字段与 FTRL 历史配置不一致")
        self.store = store
        self.spec = spec
        self._token_cache: dict[
            tuple[str, int],
            tuple[dict[str, str], str],
        ] = {}

    def feature_names(self) -> list[str]:
        return self.spec.output_columns()

    # 功能 把单个类别的历史计数转换为当前版本的稳定桶
    # 参数 rolling_exposures 最近窗口曝光
    # 参数 cumulative_exposures 累计历史曝光
    # 参数 cumulative_clicks 累计历史点击
    # 参数 prior 目标日期历史整体点击率
    # 返回 str 稳定类别桶
    def _token(
        self,
        rolling_exposures: int,
        cumulative_exposures: int,
        cumulative_clicks: int,
        prior: float,
    ) -> str:
        rolling_bucket = (
            int(rolling_exposures).bit_length()
            if rolling_exposures > 0
            else 0
        )
        token = f"r{rolling_bucket}"
        if self.spec.variant in {"cumulative_counts", "historical_ctr"}:
            exposure_bucket = (
                int(cumulative_exposures).bit_length()
                if cumulative_exposures > 0
                else 0
            )
            click_bucket = (
                int(cumulative_clicks).bit_length()
                if cumulative_clicks > 0
                else 0
            )
            token += f"|e{exposure_bucket}|c{click_bucket}"
        if self.spec.variant == "historical_ctr":
            ctr = (
                cumulative_clicks + self.spec.smoothing * prior
            ) / (cumulative_exposures + self.spec.smoothing)
            ctr_bucket = int(np.floor(np.clip(ctr, 0.0, 1.0) * 100))
            token += f"|t{ctr_bucket}"
        return token

    # 功能 缓存目标日期单个字段的类别到最终桶映射
    # 参数 column 历史统计字段
    # 参数 target_day 目标日期
    # 返回 tuple 已知类别映射和未知类别回退桶
    def _token_lookup(
        self,
        column: str,
        target_day: int,
    ) -> tuple[dict[str, str], str]:
        key = (column, int(target_day))
        if key in self._token_cache:
            return self._token_cache[key]
        rolling_lookup, _ = self.store.lookup_stats(
            column,
            int(target_day),
            self.spec.rolling_window_days,
        )
        exposure_lookup, click_lookup = self.store.lookup_stats(
            column,
            int(target_day),
            None,
        )
        prior = self.store.historical_prior(
            int(target_day),
            None,
            self.spec.cold_start_prior,
        )
        known_values = set(rolling_lookup) | set(exposure_lookup) | set(click_lookup)
        lookup = {
            value: self._token(
                rolling_lookup.get(value, 0),
                exposure_lookup.get(value, 0),
                click_lookup.get(value, 0),
                prior,
            )
            for value in known_values
        }
        fallback = self._token(0, 0, 0, prior)
        self._token_cache[key] = (lookup, fallback)
        return lookup, fallback

    # 功能 为当前批次生成最近频次 累计计数和平滑 CTR 类别桶
    # 参数 frame 当前基础类别特征
    # 参数 hour_codes 当前样本小时编码
    # 返回 pd.DataFrame 每个历史字段固定贡献一个类别特征
    def transform(
        self,
        frame: pd.DataFrame,
        hour_codes: np.ndarray,
    ) -> pd.DataFrame:
        if len(frame) != len(hour_codes):
            raise ValueError("历史特征输入行数与时间编码数量不一致")
        normalized = normalize_categorical_frame(
            frame,
            self.spec.columns,
        ).reset_index(drop=True)
        days = extract_day_codes(hour_codes)
        column_tokens: dict[str, pd.Series] = {}
        for column in self.spec.columns:
            tokens = pd.Series("", index=np.arange(len(frame)), dtype="string")
            for target_day in np.unique(days):
                mask = days == target_day
                values = normalized.loc[mask, column]
                lookup, fallback = self._token_lookup(column, int(target_day))
                mapped = values.map(lookup).astype("string").fillna(fallback)
                tokens.loc[mask] = mapped.to_numpy()
            column_tokens[column] = tokens
        result = pd.DataFrame(index=np.arange(len(frame)))
        for group, group_columns in self.spec.groups.items():
            output_name = f"history__{self.spec.variant}__{group}"
            if len(group_columns) == 1:
                result[output_name] = column_tokens[group_columns[0]]
                continue
            grouped = pd.Series("", index=result.index, dtype="string")
            for column_index, column in enumerate(group_columns):
                separator = "" if column_index == 0 else "\x1e"
                grouped = (
                    grouped
                    + separator
                    + column
                    + ":"
                    + column_tokens[column]
                )
            result[output_name] = grouped
        return result.reset_index(drop=True)


# 功能 构造历史存储缓存身份信息
# 参数 input_path 原始训练文件
# 参数 boundaries 时间切分边界
# 参数 columns 历史统计字段
# 返回 dict 缓存身份信息
def historical_store_identity(
    input_path: Path,
    boundaries: TimeSplitBoundaries,
    columns: list[str],
) -> dict[str, Any]:
    stat = input_path.stat()
    return {
        "input_path": str(input_path.resolve()),
        "input_size_bytes": int(stat.st_size),
        "input_modified_ns": int(stat.st_mtime_ns),
        "train_start_code": int(boundaries.train_start_code),
        "train_end_code": int(boundaries.train_end_code),
        "columns": list(columns),
    }


# 功能 加载匹配缓存或扫描原始训练窗口构造历史存储
# 参数 input_path 原始训练文件
# 参数 chunksize 扫描块大小
# 参数 boundaries 时间切分边界
# 参数 spec 历史特征配置
# 返回 tuple 历史存储 准备耗时 是否命中缓存
def load_or_build_historical_store(
    input_path: Path,
    chunksize: int,
    boundaries: TimeSplitBoundaries,
    spec: HistoricalFeatureSpec,
) -> tuple[HistoricalClickStore, float, bool]:
    started_at = time.perf_counter()
    identity = historical_store_identity(input_path, boundaries, spec.columns)
    if spec.store_path.is_file():
        payload = joblib.load(spec.store_path)
        if (
            isinstance(payload, dict)
            and payload.get("identity") == identity
            and isinstance(payload.get("store"), HistoricalClickStore)
        ):
            return payload["store"], time.perf_counter() - started_at, True

    store, _ = build_historical_click_store(
        input_path=input_path,
        chunksize=chunksize,
        boundaries=boundaries,
        feature_columns=spec.columns,
    )
    spec.store_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = spec.store_path.with_suffix(spec.store_path.suffix + ".tmp")
    try:
        joblib.dump(
            {"identity": identity, "store": store},
            temporary,
            compress=3,
        )
        temporary.replace(spec.store_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return store, time.perf_counter() - started_at, False


# 功能 审计历史存储的日期可见性 计数一致性和冷启动边界
# 参数 store 历史点击存储
# 参数 validation_day 验证日期
# 参数 rolling_window_days 最近窗口日数
# 参数 cold_start_prior 首日先验
# 返回 dict 自动泄漏审计结果
def create_ftrl_historical_leakage_audit(
    store: HistoricalClickStore,
    validation_day: int,
    rolling_window_days: int,
    cold_start_prior: float,
) -> dict[str, Any]:
    training_days = sorted(store.daily_rows)
    targets = [*training_days, int(validation_day)]
    visibility = {
        str(day): store.source_days(day, None)
        for day in targets
    }
    rolling_visibility = {
        str(day): store.source_days(day, rolling_window_days)
        for day in targets
    }
    exposure_totals_match = all(
        sum(store.daily_exposures[column].get(day, {}).values())
        == store.daily_rows[day]
        for column in store.feature_columns
        for day in training_days
    )
    click_totals_match = all(
        sum(store.daily_clicks[column].get(day, {}).values())
        == store.daily_total_clicks[day]
        for column in store.feature_columns
        for day in training_days
    )
    clicks_do_not_exceed_exposures = all(
        click_count
        <= store.daily_exposures[column].get(day, {}).get(value, 0)
        for column in store.feature_columns
        for day in training_days
        for value, click_count in store.daily_clicks[column].get(day, {}).items()
    )
    checks = {
        "source_days_strictly_before_target": {
            "passed": all(
                all(source < target for source in store.source_days(target, None))
                for target in targets
            ),
            "evidence": visibility,
        },
        "rolling_window_is_strict_and_bounded": {
            "passed": all(
                len(sources) <= rolling_window_days
                and all(source < int(target) for source in sources)
                for target, sources in rolling_visibility.items()
            ),
            "evidence": rolling_visibility,
        },
        "first_training_day_is_cold_start": {
            "passed": (
                store.source_days(training_days[0], None) == []
                and store.historical_prior(
                    training_days[0],
                    None,
                    cold_start_prior,
                )
                == cold_start_prior
            ),
            "evidence": {
                "target_day": training_days[0],
                "source_days": store.source_days(training_days[0], None),
                "cold_start_prior": cold_start_prior,
            },
        },
        "validation_uses_only_training_days": {
            "passed": store.source_days(validation_day, None) == training_days,
            "evidence": {
                "target_day": validation_day,
                "source_days": store.source_days(validation_day, None),
                "expected_days": training_days,
            },
        },
        "daily_exposure_totals_match_rows": {
            "passed": exposure_totals_match,
        },
        "daily_click_totals_match_labels": {
            "passed": click_totals_match,
        },
        "category_clicks_do_not_exceed_exposures": {
            "passed": clicks_do_not_exceed_exposures,
        },
    }
    result = {
        "passed": all(bool(check["passed"]) for check in checks.values()),
        "contract": "每条样本只使用严格早于自身日期的完整曝光和点击统计",
        "checks": checks,
    }
    return json.loads(json.dumps(result, ensure_ascii=False))

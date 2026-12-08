from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.core.project import (
    DERIVED_TIME_FEATURE,
    ID_COLUMN,
    TARGET_COLUMN,
    TIME_COLUMN,
    TimeSplitBoundaries,
)


@dataclass
class SampledTrainingData:
    """一次扫描得到的训练样本和完整切分统计"""

    features: pd.DataFrame
    labels: np.ndarray
    split_counts: dict[str, int]
    hour_codes: np.ndarray | None = None


# 功能 使用随机种子充分混合无符号 64 位哈希
# 参数 hashes 原始无符号 64 位哈希数组
# 参数 seed 随机种子
# 返回 np.ndarray 混合后的无符号 64 位哈希数组
def mix_hashes_with_seed(hashes: np.ndarray, seed: int) -> np.ndarray:
    max_uint64 = int(np.iinfo(np.uint64).max)
    with np.errstate(over="ignore"):
        mixed = (
            hashes
            + np.uint64(seed % (max_uint64 + 1))
            + np.uint64(0x9E3779B97F4A7C15)
        )
        mixed = (mixed ^ (mixed >> np.uint64(30))) * np.uint64(
            0xBF58476D1CE4E5B9
        )
        mixed = (mixed ^ (mixed >> np.uint64(27))) * np.uint64(
            0x94D049BB133111EB
        )
        return mixed ^ (mixed >> np.uint64(31))


# 功能 根据样本标识和随机种子生成可复现抽样掩码
# 参数 identifiers 样本标识序列
# 参数 fraction 抽样比例
# 参数 seed 随机种子
# 返回 np.ndarray 布尔抽样掩码
def stable_sample_mask(
    identifiers: pd.Series,
    fraction: float,
    seed: int,
) -> np.ndarray:
    if not 0 < fraction <= 1:
        raise ValueError("fraction 必须在零到一之间")
    if fraction == 1:
        # 全量抽样直接返回 避免浮点上限舍入为二的六十四次方
        return np.ones(len(identifiers), dtype=bool)
    hashes = pd.util.hash_pandas_object(
        identifiers,
        index=False,
    ).to_numpy(dtype=np.uint64, copy=False)
    mixed = mix_hashes_with_seed(hashes, seed)
    threshold = np.uint64(
        round(fraction * int(np.iinfo(np.uint64).max))
    )
    return mixed <= threshold


# 功能 从原始数据中提取并排列模型输入特征
# 参数 frame 原始样本表
# 参数 feature_columns 目标特征顺序
# 返回 pd.DataFrame 模型特征表
def prepare_features(
    frame: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    raw_feature_columns = [
        column
        for column in feature_columns
        if column != DERIVED_TIME_FEATURE
    ]
    missing_columns = sorted(set(raw_feature_columns) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"数据缺少特征字段 {missing_columns}")
    if TIME_COLUMN not in frame.columns:
        raise ValueError(f"数据缺少时间字段 {TIME_COLUMN}")

    features = frame[raw_feature_columns].copy()
    features.insert(
        0,
        DERIVED_TIME_FEATURE,
        frame[TIME_COLUMN].astype("int64") % 100,
    )
    return features[feature_columns]


# 功能 扫描完整原始数据并抽取统一训练样本
# 参数 input_path 原始训练数据路径
# 参数 chunksize 单个读取块行数
# 参数 boundaries 训练和验证时间边界
# 参数 feature_columns 模型特征顺序
# 参数 sample_fraction 训练期抽样比例
# 参数 random_seed 稳定抽样随机种子
# 参数 include_hour_codes 是否保留样本原始时间编码
# 参数 progress_interval_chunks 进度输出间隔块数
# 返回 SampledTrainingData 训练样本和切分统计
def collect_training_sample(
    input_path: Path,
    chunksize: int,
    boundaries: TimeSplitBoundaries,
    feature_columns: list[str],
    sample_fraction: float,
    random_seed: int,
    include_hour_codes: bool = False,
    progress_interval_chunks: int = 20,
) -> SampledTrainingData:
    if chunksize <= 0:
        raise ValueError("chunksize 必须大于零")
    if progress_interval_chunks <= 0:
        raise ValueError("progress_interval_chunks 必须大于零")

    raw_feature_columns = [
        column
        for column in feature_columns
        if column != DERIVED_TIME_FEATURE
    ]
    usecols = list(dict.fromkeys([
        ID_COLUMN,
        TARGET_COLUMN,
        TIME_COLUMN,
        *raw_feature_columns,
    ]))
    feature_parts: list[pd.DataFrame] = []
    label_parts: list[np.ndarray] = []
    hour_parts: list[np.ndarray] = []
    split_counts = {
        "train_rows": 0,
        "train_clicks": 0,
        "validation_rows": 0,
        "validation_clicks": 0,
        "excluded_rows": 0,
    }
    processed_rows = 0
    sampled_rows = 0
    started_at = time.perf_counter()

    reader = pd.read_csv(
        input_path,
        usecols=usecols,
        chunksize=chunksize,
        compression="infer",
        low_memory=False,
    )
    for chunk_index, chunk in enumerate(reader):
        hour_codes = chunk[TIME_COLUMN].to_numpy(dtype=np.int64, copy=False)
        labels = chunk[TARGET_COLUMN].to_numpy(dtype=np.int8, copy=False)
        train_mask = (
            (hour_codes >= boundaries.train_start_code)
            & (hour_codes < boundaries.train_end_code)
        )
        validation_mask = (
            (hour_codes >= boundaries.validation_start_code)
            & (hour_codes < boundaries.validation_end_code)
        )
        split_counts["train_rows"] += int(train_mask.sum())
        split_counts["train_clicks"] += int(labels[train_mask].sum())
        split_counts["validation_rows"] += int(validation_mask.sum())
        split_counts["validation_clicks"] += int(labels[validation_mask].sum())
        split_counts["excluded_rows"] += int((~(train_mask | validation_mask)).sum())

        train_frame = chunk.loc[train_mask]
        if not train_frame.empty:
            selected_mask = stable_sample_mask(
                train_frame[ID_COLUMN],
                fraction=sample_fraction,
                seed=random_seed,
            )
            selected = train_frame.loc[selected_mask]
            if not selected.empty:
                feature_parts.append(prepare_features(selected, feature_columns))
                label_parts.append(
                    selected[TARGET_COLUMN].to_numpy(dtype=np.int8, copy=True)
                )
                if include_hour_codes:
                    hour_parts.append(
                        selected[TIME_COLUMN].to_numpy(dtype=np.int64, copy=True)
                    )
                sampled_rows += len(selected)

        processed_rows += len(chunk)
        if chunk_index == 0 or (chunk_index + 1) % progress_interval_chunks == 0:
            elapsed = time.perf_counter() - started_at
            print(
                f"训练扫描 已处理 {processed_rows:,} 行 "
                f"已抽取 {sampled_rows:,} 行 耗时 {elapsed:.1f} 秒",
                flush=True,
            )

    if not feature_parts:
        raise ValueError("训练窗口没有抽取到样本")
    features = pd.concat(feature_parts, ignore_index=True)
    labels = np.concatenate(label_parts)
    sample_hours = np.concatenate(hour_parts) if include_hour_codes else None
    if len(features) != len(labels):
        raise ValueError("训练特征和标签数量不一致")
    if sample_hours is not None and len(sample_hours) != len(labels):
        raise ValueError("训练时间编码和标签数量不一致")
    return SampledTrainingData(
        features=features,
        labels=labels,
        split_counts=split_counts,
        hour_codes=sample_hours,
    )


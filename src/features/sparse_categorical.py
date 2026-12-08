from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import OneHotEncoder


@dataclass(frozen=True)
class HashCollisionStats:
    """训练样本类别映射到哈希桶后的冲突统计"""

    unique_tokens: int
    occupied_buckets: int
    collision_count: int
    collision_rate: float


# 功能 统一类别值类型并固定特征顺序
# 参数 frame 原始特征表
# 参数 feature_columns 目标特征顺序
# 返回 pd.DataFrame 只包含字符串类别值的特征表
def normalize_categorical_frame(
    frame: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    missing_columns = sorted(set(feature_columns) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"数据缺少类别特征 {missing_columns}")

    normalized = frame.loc[:, feature_columns].copy()
    for column in feature_columns:
        # 字符串化保证训练和推理阶段使用同一类别表示
        normalized[column] = (
            normalized[column]
            .astype("string")
            .fillna("__MISSING__")
        )
    return normalized


# 功能 计算 CSR 稀疏矩阵实际占用字节数
# 参数 matrix CSR 稀疏矩阵
# 返回 int 数据 索引和行指针占用的总字节数
def sparse_matrix_bytes(matrix: sparse.csr_matrix) -> int:
    return int(
        matrix.data.nbytes
        + matrix.indices.nbytes
        + matrix.indptr.nbytes
    )


# 功能 使用 SplitMix64 混合无符号哈希
# 参数 values 原始无符号哈希数组
# 参数 salt 特征字段对应的固定盐值
# 返回 np.ndarray 混合后的无符号哈希数组
def mix_uint64(values: np.ndarray, salt: np.uint64) -> np.ndarray:
    with np.errstate(over="ignore"):
        mixed = values + salt + np.uint64(0x9E3779B97F4A7C15)
        mixed = (mixed ^ (mixed >> np.uint64(30))) * np.uint64(
            0xBF58476D1CE4E5B9
        )
        mixed = (mixed ^ (mixed >> np.uint64(27))) * np.uint64(
            0x94D049BB133111EB
        )
        return mixed ^ (mixed >> np.uint64(31))


# 功能 为特征字段生成跨进程稳定的盐值
# 参数 column 特征字段名称
# 返回 np.uint64 固定盐值
def stable_column_salt(column: str) -> np.uint64:
    digest = hashlib.blake2b(
        column.encode("utf-8"),
        digest_size=8,
        person=b"ctr-hash",
    ).digest()
    return np.uint64(int.from_bytes(digest, byteorder="little"))


class RareCategoryOneHotEncoder:
    """带低频合并和未知类别处理的独热编码器"""

    def __init__(
        self,
        feature_columns: list[str],
        min_frequency: int,
    ) -> None:
        if not feature_columns:
            raise ValueError("feature_columns 不能为空")
        if min_frequency < 2:
            raise ValueError("min_frequency 必须至少为二")

        self.feature_columns = list(feature_columns)
        self.min_frequency = int(min_frequency)
        self.encoder = OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=self.min_frequency,
            sparse_output=True,
            dtype=np.float32,
        )
        self._category_sets: dict[str, frozenset[str]] | None = None

    # 功能 在训练样本上学习类别集合和低频桶
    # 参数 frame 训练类别特征表
    # 返回 RareCategoryOneHotEncoder 已拟合编码器
    def fit(self, frame: pd.DataFrame) -> RareCategoryOneHotEncoder:
        normalized = normalize_categorical_frame(frame, self.feature_columns)
        self.encoder.fit(normalized)
        self._category_sets = {
            column: frozenset(str(value) for value in categories)
            for column, categories in zip(
                self.feature_columns,
                self.encoder.categories_,
                strict=True,
            )
        }
        return self

    # 功能 将类别特征转换为低频合并后的独热稀疏矩阵
    # 参数 frame 待编码类别特征表
    # 返回 sparse.csr_matrix 独热稀疏矩阵
    def transform(self, frame: pd.DataFrame) -> sparse.csr_matrix:
        if self._category_sets is None:
            raise RuntimeError("独热编码器尚未拟合")
        normalized = normalize_categorical_frame(frame, self.feature_columns)
        return self.encoder.transform(normalized).tocsr()

    # 功能 统计验证数据相对训练样本出现的未知类别单元格
    # 参数 frame 待检查类别特征表
    # 返回 dict 每个字段的未知类别数量
    def count_unknown_cells(self, frame: pd.DataFrame) -> dict[str, int]:
        if self._category_sets is None:
            raise RuntimeError("独热编码器尚未拟合")
        normalized = normalize_categorical_frame(frame, self.feature_columns)
        return {
            column: int((~normalized[column].isin(self._category_sets[column])).sum())
            for column in self.feature_columns
        }

    # 功能 返回训练样本中各字段观察到的原始类别
    # 参数 无
    # 返回 dict 字段到类别集合的映射
    def observed_categories(self) -> dict[str, frozenset[str]]:
        if self._category_sets is None:
            raise RuntimeError("独热编码器尚未拟合")
        return dict(self._category_sets)

    # 功能 返回低频合并后的独热维度
    # 参数 无
    # 返回 int 编码后特征数量
    def output_feature_count(self) -> int:
        if self._category_sets is None:
            raise RuntimeError("独热编码器尚未拟合")
        return int(len(self.encoder.get_feature_names_out(self.feature_columns)))


class StableFeatureHasher:
    """使用字段命名空间的稳定类别特征哈希器"""

    def __init__(
        self,
        feature_columns: list[str],
        n_features: int,
    ) -> None:
        if not feature_columns:
            raise ValueError("feature_columns 不能为空")
        if n_features <= 0:
            raise ValueError("n_features 必须大于零")
        if n_features > np.iinfo(np.int32).max:
            raise ValueError("n_features 不能超过 int32 索引上限")

        self.feature_columns = list(feature_columns)
        self.n_features = int(n_features)
        self._salts = {
            column: stable_column_salt(column)
            for column in self.feature_columns
        }

    # 功能 将类别特征映射为固定维度 CSR 稀疏矩阵
    # 参数 frame 待编码类别特征表
    # 返回 sparse.csr_matrix 每行每个字段贡献一个非零值
    def transform(self, frame: pd.DataFrame) -> sparse.csr_matrix:
        normalized = normalize_categorical_frame(frame, self.feature_columns)
        row_count = len(normalized)
        field_count = len(self.feature_columns)
        element_count = row_count * field_count

        indices = np.empty(element_count, dtype=np.int32)
        for field_index, column in enumerate(self.feature_columns):
            # Pandas 哈希负责批量处理类别值 字段盐值用于隔离命名空间
            value_hashes = pd.util.hash_pandas_object(
                normalized[column],
                index=False,
            ).to_numpy(dtype=np.uint64, copy=False)
            bucket_indices = mix_uint64(
                value_hashes,
                self._salts[column],
            ) % np.uint64(self.n_features)
            indices[field_index::field_count] = bucket_indices.astype(
                np.int32,
                copy=False,
            )

        data = np.ones(element_count, dtype=np.float32)
        indptr = np.arange(
            0,
            element_count + 1,
            field_count,
            dtype=np.int64,
        )
        matrix = sparse.csr_matrix(
            (data, indices, indptr),
            shape=(row_count, self.n_features),
            dtype=np.float32,
        )
        # 同一样本内发生碰撞时合并重复列并累加取值
        matrix.sum_duplicates()
        matrix.sort_indices()
        return matrix

    # 功能 计算训练样本唯一类别在当前哈希空间中的实际冲突
    # 参数 category_sets 按字段分组的训练类别集合
    # 返回 HashCollisionStats 哈希桶占用和冲突统计
    def collision_stats(
        self,
        category_sets: dict[str, Iterable[str]],
    ) -> HashCollisionStats:
        all_buckets: list[np.ndarray] = []
        unique_tokens = 0

        for column in self.feature_columns:
            if column not in category_sets:
                raise ValueError(f"类别集合缺少字段 {column}")
            values = list(category_sets[column])
            unique_tokens += len(values)
            if not values:
                continue
            value_hashes = pd.util.hash_pandas_object(
                pd.Series(values, dtype="string"),
                index=False,
            ).to_numpy(dtype=np.uint64, copy=False)
            buckets = mix_uint64(
                value_hashes,
                self._salts[column],
            ) % np.uint64(self.n_features)
            all_buckets.append(buckets)

        occupied_buckets = (
            int(len(np.unique(np.concatenate(all_buckets))))
            if all_buckets
            else 0
        )
        collision_count = unique_tokens - occupied_buckets
        collision_rate = (
            collision_count / unique_tokens
            if unique_tokens
            else 0.0
        )
        return HashCollisionStats(
            unique_tokens=unique_tokens,
            occupied_buckets=occupied_buckets,
            collision_count=collision_count,
            collision_rate=collision_rate,
        )

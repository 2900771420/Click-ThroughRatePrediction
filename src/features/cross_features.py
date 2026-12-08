from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from src.features.sparse_categorical import normalize_categorical_frame


RARE_CROSS_VALUE = "__RARE_CROSS__"


# 功能 为流式哈希模型直接生成原始交叉类别
# 参数 frame 当前基础特征批次
# 参数 pairs 交叉名称 左字段和右字段
# 返回 pd.DataFrame 原始交叉类别表
def build_raw_hashed_crosses(
    frame: pd.DataFrame,
    pairs: list[tuple[str, str, str]],
) -> pd.DataFrame:
    if not pairs:
        return pd.DataFrame(index=frame.index).reset_index(drop=True)
    names = [name for name, _, _ in pairs]
    if len(names) != len(set(names)):
        raise ValueError("交叉特征名称不能重复")
    for name, left, right in pairs:
        if not name:
            raise ValueError("交叉特征名称不能为空")
        if left == right:
            raise ValueError("交叉特征的两个字段不能相同")
    source_columns = list(
        dict.fromkeys(
            column
            for _, left, right in pairs
            for column in (left, right)
        )
    )
    normalized = normalize_categorical_frame(frame, source_columns)
    result = pd.DataFrame(index=normalized.index)
    for name, left, right in pairs:
        # 单元分隔符保证两个类别值的边界不会产生字符串歧义
        result[name] = normalized[left] + "\x1f" + normalized[right]
    return result.reset_index(drop=True)


class CrossFeatureBuilder:
    """按配置生成交叉类别并将低频组合合并到统一类别"""

    def __init__(
        self,
        groups: dict[str, list[tuple[str, str]]],
        min_frequency: int,
    ) -> None:
        if not groups:
            raise ValueError("groups 不能为空")
        if min_frequency < 2:
            raise ValueError("min_frequency 必须至少为二")
        normalized_groups: dict[str, list[tuple[str, str]]] = {}
        seen_names: set[str] = set()
        for group, pairs in groups.items():
            if not pairs:
                raise ValueError(f"交叉组 {group} 不能为空")
            normalized_groups[group] = []
            for left, right in pairs:
                if left == right:
                    raise ValueError("交叉特征的两个字段不能相同")
                name = self.feature_name(left, right)
                if name in seen_names:
                    raise ValueError(f"重复交叉特征 {name}")
                seen_names.add(name)
                normalized_groups[group].append((left, right))
        self.groups = normalized_groups
        self.min_frequency = int(min_frequency)
        self._frequent_values: dict[str, frozenset[str]] | None = None

    @staticmethod
    def feature_name(left: str, right: str) -> str:
        return f"cross__{left}__{right}"

    def feature_names(self, group_names: Iterable[str] | None = None) -> list[str]:
        selected = list(self.groups) if group_names is None else list(group_names)
        unknown = sorted(set(selected) - set(self.groups))
        if unknown:
            raise ValueError(f"未知交叉特征组 {unknown}")
        return [
            self.feature_name(left, right)
            for group in selected
            for left, right in self.groups[group]
        ]

    def _raw_features(self, frame: pd.DataFrame) -> pd.DataFrame:
        source_columns = list(dict.fromkeys(
            column
            for pairs in self.groups.values()
            for pair in pairs
            for column in pair
        ))
        normalized = normalize_categorical_frame(frame, source_columns)
        result = pd.DataFrame(index=normalized.index)
        for pairs in self.groups.values():
            for left, right in pairs:
                name = self.feature_name(left, right)
                # 单元分隔符不会出现在 Avazu 十六进制和整数类别中
                result[name] = normalized[left] + "\x1f" + normalized[right]
        return result.reset_index(drop=True)

    # 功能 在训练数据上学习达到频次阈值的交叉类别
    # 参数 frame 训练基础特征表
    # 返回 CrossFeatureBuilder 已拟合构造器
    def fit(self, frame: pd.DataFrame) -> CrossFeatureBuilder:
        raw = self._raw_features(frame)
        self._frequent_values = {
            column: frozenset(
                str(value)
                for value in raw[column].value_counts().loc[
                    lambda counts: counts >= self.min_frequency
                ].index
            )
            for column in raw.columns
        }
        return self

    # 功能 生成交叉类别并把低频和未见组合映射到统一类别
    # 参数 frame 待转换基础特征表
    # 参数 group_names 需要返回的交叉组
    # 返回 pd.DataFrame 受控基数的交叉类别特征
    def transform(
        self,
        frame: pd.DataFrame,
        group_names: Iterable[str] | None = None,
    ) -> pd.DataFrame:
        if self._frequent_values is None:
            raise RuntimeError("交叉特征构造器尚未拟合")
        names = self.feature_names(group_names)
        raw = self._raw_features(frame)
        result = pd.DataFrame(index=raw.index)
        for column in names:
            frequent = self._frequent_values[column]
            result[column] = raw[column].where(
                raw[column].isin(frequent),
                RARE_CROSS_VALUE,
            )
        return result.reset_index(drop=True)

    def category_counts(self) -> dict[str, int]:
        if self._frequent_values is None:
            raise RuntimeError("交叉特征构造器尚未拟合")
        return {
            column: len(values) + 1
            for column, values in self._frequent_values.items()
        }


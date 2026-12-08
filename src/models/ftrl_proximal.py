from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy import sparse


STATE_VERSION = 1


@dataclass(frozen=True)
class FTRLUpdateStats:
    """一次增量更新的行数 耗时和训练损失"""

    rows: int
    nonzero_values: int
    mean_log_loss: float
    elapsed_seconds: float
    rows_per_second: float

    # 功能 将更新统计转换为可序列化字典
    # 参数 无
    # 返回 dict 更新统计
    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


class FTRLProximal:
    """用于高维稀疏二分类的 FTRL-Proximal 在线优化器"""

    def __init__(
        self,
        dimension: int,
        alpha: float,
        beta: float,
        l1: float,
        l2: float,
        fit_intercept: bool = True,
        probability_clip: float = 1e-7,
        state_dtype: str | np.dtype = np.float64,
    ) -> None:
        if dimension <= 0:
            raise ValueError("dimension 必须大于零")
        if alpha <= 0:
            raise ValueError("alpha 必须大于零")
        if beta < 0:
            raise ValueError("beta 不能为负数")
        if l1 < 0 or l2 < 0:
            raise ValueError("l1 和 l2 不能为负数")
        if not 0 < probability_clip < 0.5:
            raise ValueError("probability_clip 必须在零到二分之一之间")
        dtype = np.dtype(state_dtype)
        if dtype not in {np.dtype(np.float32), np.dtype(np.float64)}:
            raise ValueError("state_dtype 只支持 float32 或 float64")

        self.dimension = int(dimension)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.l1 = float(l1)
        self.l2 = float(l2)
        self.fit_intercept = bool(fit_intercept)
        self.probability_clip = float(probability_clip)
        self.state_dtype = dtype

        # z 和 n 的长度只由哈希空间决定 不随训练样本数增长
        self.z = np.zeros(self.dimension, dtype=self.state_dtype)
        self.n = np.zeros(self.dimension, dtype=self.state_dtype)
        self.intercept_z = 0.0
        self.intercept_n = 0.0
        self.samples_seen = 0
        self.nonzero_values_seen = 0

    # 功能 更新后续增量训练使用的学习率 不改变已有优化器状态
    # 参数 alpha 新学习率
    # 返回 无
    def set_alpha(self, alpha: float) -> None:
        if alpha <= 0:
            raise ValueError("alpha 必须大于零")
        self.alpha = float(alpha)

    # 功能 根据当前 z 和 n 惰性计算指定哈希桶权重
    # 参数 indices 哈希桶索引
    # 返回 np.ndarray 指定桶的当前权重
    def weights_for_indices(self, indices: np.ndarray) -> np.ndarray:
        normalized = np.asarray(indices)
        if normalized.ndim != 1:
            raise ValueError("indices 必须是一维数组")
        if normalized.size == 0:
            return np.empty(0, dtype=np.float64)
        if not np.issubdtype(normalized.dtype, np.integer):
            raise TypeError("indices 必须是整数数组")
        if int(normalized.min()) < 0 or int(normalized.max()) >= self.dimension:
            raise ValueError("indices 超出哈希空间")

        z = self.z[normalized].astype(np.float64, copy=False)
        n = self.n[normalized].astype(np.float64, copy=False)
        denominator = (self.beta + np.sqrt(n)) / self.alpha + self.l2
        weights = np.zeros_like(z, dtype=np.float64)
        active = np.abs(z) > self.l1
        weights[active] = -(
            z[active] - np.sign(z[active]) * self.l1
        ) / denominator[active]
        return weights

    # 功能 根据当前截距状态惰性计算截距权重
    # 参数 无
    # 返回 float 当前截距权重
    def intercept_weight(self) -> float:
        if not self.fit_intercept or abs(self.intercept_z) <= self.l1:
            return 0.0
        denominator = (
            (self.beta + np.sqrt(self.intercept_n)) / self.alpha + self.l2
        )
        return float(
            -(
                self.intercept_z
                - np.sign(self.intercept_z) * self.l1
            )
            / denominator
        )

    # 功能 将输入转换为规范 CSR 并校验维度和有限数值
    # 参数 matrix 输入稀疏矩阵
    # 返回 sparse.csr_matrix 规范 CSR 矩阵
    def _validate_matrix(self, matrix: sparse.spmatrix) -> sparse.csr_matrix:
        if not sparse.issparse(matrix):
            raise TypeError("matrix 必须是 SciPy 稀疏矩阵")
        normalized = matrix.tocsr(copy=True)
        if normalized.ndim != 2 or normalized.shape[1] != self.dimension:
            raise ValueError(
                f"matrix 特征维度必须等于 {self.dimension}"
            )
        if not np.isfinite(normalized.data).all():
            raise ValueError("matrix 包含非有限数值")
        # 同一行哈希碰撞产生的重复桶必须先合并再计算梯度
        normalized.sum_duplicates()
        normalized.eliminate_zeros()
        normalized.sort_indices()
        return normalized

    # 功能 校验二分类标签并转换为 float64
    # 参数 labels 原始标签
    # 参数 expected_rows 期望标签行数
    # 返回 np.ndarray 二分类标签
    def _validate_labels(
        self,
        labels: np.ndarray,
        expected_rows: int,
    ) -> np.ndarray:
        normalized = np.asarray(labels, dtype=np.float64)
        if normalized.ndim != 1 or len(normalized) != expected_rows:
            raise ValueError("labels 必须是一维且行数与 matrix 一致")
        if not np.isfinite(normalized).all():
            raise ValueError("labels 包含非有限数值")
        if not np.isin(normalized, [0.0, 1.0]).all():
            raise ValueError("labels 只能包含零和一")
        return normalized

    # 功能 使用数值稳定公式把 logit 转换为概率
    # 参数 logit 线性输出
    # 返回 float 未裁剪概率
    @staticmethod
    def _sigmoid_scalar(logit: float) -> float:
        if logit >= 0:
            return float(1.0 / (1.0 + np.exp(-logit)))
        exponential = np.exp(logit)
        return float(exponential / (1.0 + exponential))

    # 功能 计算稀疏样本当前线性输出
    # 参数 indices 当前样本哈希桶索引
    # 参数 values 当前样本稀疏值
    # 返回 tuple 线性输出和当前特征权重
    def _row_logit_and_weights(
        self,
        indices: np.ndarray,
        values: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        weights = self.weights_for_indices(indices)
        logit = float(np.dot(weights, values))
        if self.fit_intercept:
            logit += self.intercept_weight()
        if not np.isfinite(logit):
            raise FloatingPointError("FTRL logit 变为非有限数值")
        return logit, weights

    # 功能 使用一个稀疏批次按原始行顺序更新 FTRL 状态
    # 参数 matrix 稀疏特征矩阵
    # 参数 labels 二分类标签
    # 返回 FTRLUpdateStats 更新统计
    def partial_fit(
        self,
        matrix: sparse.spmatrix,
        labels: np.ndarray,
    ) -> FTRLUpdateStats:
        normalized = self._validate_matrix(matrix)
        targets = self._validate_labels(labels, normalized.shape[0])
        started_at = time.perf_counter()
        loss_sum = 0.0

        for row_index, target in enumerate(targets):
            start = normalized.indptr[row_index]
            end = normalized.indptr[row_index + 1]
            indices = normalized.indices[start:end]
            values = normalized.data[start:end].astype(np.float64, copy=False)
            logit, weights = self._row_logit_and_weights(indices, values)
            probability = self._sigmoid_scalar(logit)
            clipped = float(
                np.clip(
                    probability,
                    self.probability_clip,
                    1.0 - self.probability_clip,
                )
            )
            loss_sum += -(
                target * np.log(clipped)
                + (1.0 - target) * np.log1p(-clipped)
            )
            gradient_scale = probability - target

            if indices.size > 0:
                gradients = gradient_scale * values
                old_n = self.n[indices].astype(np.float64, copy=False)
                new_n = old_n + gradients * gradients
                sigma = (np.sqrt(new_n) - np.sqrt(old_n)) / self.alpha
                new_z = (
                    self.z[indices].astype(np.float64, copy=False)
                    + gradients
                    - sigma * weights
                )
                if not np.isfinite(new_z).all() or not np.isfinite(new_n).all():
                    raise FloatingPointError("FTRL 特征状态变为非有限数值")
                self.z[indices] = new_z.astype(self.state_dtype, copy=False)
                self.n[indices] = new_n.astype(self.state_dtype, copy=False)

            if self.fit_intercept:
                intercept_weight = self.intercept_weight()
                old_intercept_n = self.intercept_n
                new_intercept_n = old_intercept_n + gradient_scale * gradient_scale
                sigma = (
                    np.sqrt(new_intercept_n) - np.sqrt(old_intercept_n)
                ) / self.alpha
                new_intercept_z = (
                    self.intercept_z
                    + gradient_scale
                    - sigma * intercept_weight
                )
                if not np.isfinite(new_intercept_z) or not np.isfinite(
                    new_intercept_n
                ):
                    raise FloatingPointError("FTRL 截距状态变为非有限数值")
                self.intercept_z = float(new_intercept_z)
                self.intercept_n = float(new_intercept_n)

        elapsed_seconds = time.perf_counter() - started_at
        rows = int(normalized.shape[0])
        nonzero_values = int(normalized.nnz)
        self.samples_seen += rows
        self.nonzero_values_seen += nonzero_values
        return FTRLUpdateStats(
            rows=rows,
            nonzero_values=nonzero_values,
            mean_log_loss=(float(loss_sum / rows) if rows > 0 else 0.0),
            elapsed_seconds=elapsed_seconds,
            rows_per_second=(rows / elapsed_seconds if elapsed_seconds > 0 else 0.0),
        )

    # 功能 计算稀疏批次中每行的线性输出但不修改模型状态
    # 参数 matrix 稀疏特征矩阵
    # 返回 np.ndarray 每行线性输出
    def decision_function(self, matrix: sparse.spmatrix) -> np.ndarray:
        normalized = self._validate_matrix(matrix)
        logits = np.empty(normalized.shape[0], dtype=np.float64)
        for row_index in range(normalized.shape[0]):
            start = normalized.indptr[row_index]
            end = normalized.indptr[row_index + 1]
            indices = normalized.indices[start:end]
            values = normalized.data[start:end].astype(np.float64, copy=False)
            logits[row_index], _ = self._row_logit_and_weights(indices, values)
        return logits

    # 功能 预测点击类别概率并执行数值安全裁剪
    # 参数 matrix 稀疏特征矩阵
    # 返回 np.ndarray 点击概率
    def predict_proba(self, matrix: sparse.spmatrix) -> np.ndarray:
        logits = self.decision_function(matrix)
        probabilities = np.empty_like(logits)
        positive = logits >= 0
        probabilities[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
        negative_exponential = np.exp(logits[~positive])
        probabilities[~positive] = negative_exponential / (
            1.0 + negative_exponential
        )
        return np.clip(
            probabilities,
            self.probability_clip,
            1.0 - self.probability_clip,
        )

    # 功能 返回 z n 和截距状态占用字节数
    # 参数 无
    # 返回 int 状态内存字节数
    def state_bytes(self) -> int:
        return int(self.z.nbytes + self.n.nbytes + 16)

    # 功能 将模型配置和优化器状态原子写入压缩检查点
    # 参数 path 检查点路径
    # 返回 Path 实际检查点绝对路径
    def save(self, path: Path) -> Path:
        resolved = path.resolve()
        resolved.parent.mkdir(parents=True, exist_ok=True)
        temporary = resolved.with_suffix(resolved.suffix + ".tmp")
        metadata = {
            "state_version": STATE_VERSION,
            "dimension": self.dimension,
            "alpha": self.alpha,
            "beta": self.beta,
            "l1": self.l1,
            "l2": self.l2,
            "fit_intercept": self.fit_intercept,
            "probability_clip": self.probability_clip,
            "state_dtype": self.state_dtype.name,
            "intercept_z": self.intercept_z,
            "intercept_n": self.intercept_n,
            "samples_seen": self.samples_seen,
            "nonzero_values_seen": self.nonzero_values_seen,
        }
        try:
            with temporary.open("wb") as target:
                np.savez_compressed(
                    target,
                    z=self.z,
                    n=self.n,
                    metadata_json=np.array(
                        json.dumps(metadata, ensure_ascii=False),
                    ),
                )
            temporary.replace(resolved)
        finally:
            if temporary.exists():
                temporary.unlink()
        return resolved

    # 功能 从检查点恢复完整配置和优化器状态
    # 参数 path 检查点路径
    # 返回 FTRLProximal 恢复后的模型
    @classmethod
    def load(cls, path: Path) -> FTRLProximal:
        resolved = path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"FTRL 检查点不存在 {resolved}")
        with np.load(resolved, allow_pickle=False) as checkpoint:
            required = {"z", "n", "metadata_json"}
            missing = sorted(required - set(checkpoint.files))
            if missing:
                raise ValueError(f"FTRL 检查点缺少字段 {missing}")
            metadata = json.loads(str(checkpoint["metadata_json"].item()))
            if int(metadata.get("state_version", -1)) != STATE_VERSION:
                raise ValueError("FTRL 检查点版本不兼容")
            model = cls(
                dimension=int(metadata["dimension"]),
                alpha=float(metadata["alpha"]),
                beta=float(metadata["beta"]),
                l1=float(metadata["l1"]),
                l2=float(metadata["l2"]),
                fit_intercept=bool(metadata["fit_intercept"]),
                probability_clip=float(metadata["probability_clip"]),
                state_dtype=str(metadata["state_dtype"]),
            )
            z = checkpoint["z"]
            n = checkpoint["n"]
            if z.shape != (model.dimension,) or n.shape != (model.dimension,):
                raise ValueError("FTRL 检查点状态形状不正确")
            if z.dtype != model.state_dtype or n.dtype != model.state_dtype:
                raise ValueError("FTRL 检查点状态类型不正确")
            if not np.isfinite(z).all() or not np.isfinite(n).all():
                raise ValueError("FTRL 检查点包含非有限状态")
            if np.any(n < 0):
                raise ValueError("FTRL 检查点的 n 状态不能为负数")
            model.z[:] = z
            model.n[:] = n

        model.intercept_z = float(metadata["intercept_z"])
        model.intercept_n = float(metadata["intercept_n"])
        model.samples_seen = int(metadata["samples_seen"])
        model.nonzero_values_seen = int(metadata["nonzero_values_seen"])
        if (
            not np.isfinite(model.intercept_z)
            or not np.isfinite(model.intercept_n)
            or model.intercept_n < 0
            or model.samples_seen < 0
            or model.nonzero_values_seen < 0
        ):
            raise ValueError("FTRL 检查点元数据状态非法")
        return model


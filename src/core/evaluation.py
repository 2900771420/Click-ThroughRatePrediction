from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score


# 功能 计算二分类概率预测指标
# 参数 labels 真实二分类标签
# 参数 predictions 正类预测概率
# 返回 dict LogLoss 和 ROC AUC
def compute_prediction_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
) -> dict[str, float]:
    if len(labels) != len(predictions):
        raise ValueError("标签和预测数量不一致")
    if len(labels) == 0:
        raise ValueError("标签和预测不能为空")
    return {
        "log_loss": float(log_loss(labels, predictions, labels=[0, 1])),
        "roc_auc": float(roc_auc_score(labels, predictions)),
    }


# 功能 根据点击计数计算常数概率预测的 LogLoss
# 参数 rows 总行数
# 参数 clicks 点击行数
# 参数 probability 正类常数概率
# 返回 float 平均 LogLoss
def log_loss_from_counts(
    rows: int,
    clicks: int,
    probability: float,
) -> float:
    if rows <= 0:
        raise ValueError("rows 必须大于零")
    if not 0 <= clicks <= rows:
        raise ValueError("clicks 必须在零到 rows 之间")
    clipped = float(np.clip(probability, 1e-15, 1 - 1e-15))
    non_clicks = rows - clicks
    return float(
        -(
            clicks * np.log(clipped)
            + non_clicks * np.log1p(-clipped)
        )
        / rows
    )


# 功能 使用统一格式写出实验指标 JSON
# 参数 path 指标输出路径
# 参数 metrics 实验指标字典
# 返回 无
def write_metrics(path: Path, metrics: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


# 功能 读取已完成实验指标 JSON
# 参数 path 指标文件路径
# 返回 dict 实验指标字典
def load_metrics(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"实验指标不存在 {path}")
    content = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(content, dict):
        raise ValueError(f"实验指标根节点必须是字典 {path}")
    return content


from __future__ import annotations

import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_FILES = (
    "data/raw/train.gz",
    "data/raw/test.gz",
    "data/raw/sampleSubmission.gz",
)

MODEL_FILES = (
    "models/ftrl_014_cross_device_model_full/state.npz",
    "models/ftrl_018_rolling_20141027/state.npz",
    "models/ftrl_019_rolling_20141028/state.npz",
    "models/ftrl_020_rolling_20141029/state.npz",
    "models/ftrl_021_final/state.npz",
    "models/ftrl_023_decay3_rolling_20141027/state.npz",
    "models/ftrl_024_decay3_rolling_20141028/state.npz",
    "models/ftrl_025_decay3_rolling_20141029/state.npz",
    "models/ftrl_026_decay3_rolling_20141030/state.npz",
)

PREDICTION_FILES = (
    "data/processed/ftrl_018_rolling_20141027_validation.npz",
    "data/processed/ftrl_019_rolling_20141028_validation.npz",
    "data/processed/ftrl_020_rolling_20141029_validation.npz",
    "data/processed/ftrl_014_cross_device_model_full_validation.npz",
    "data/processed/ftrl_023_decay3_rolling_20141027_validation.npz",
    "data/processed/ftrl_024_decay3_rolling_20141028_validation.npz",
    "data/processed/ftrl_025_decay3_rolling_20141029_validation.npz",
    "data/processed/ftrl_026_decay3_rolling_20141030_validation.npz",
)

SUBMISSION_PATHS = (
    "data/processed/submission_ftrl_021.csv.gz",
    "data/processed/submission_ftrl_standard_checkpoint.csv.gz",
    "data/processed/submission_ftrl_decay3_checkpoint.csv.gz",
)
EXPECTED_SUBMISSION_ROWS = 4_577_464


def require_files(relative_paths: tuple[str, ...]) -> None:
    missing = [value for value in relative_paths if not (PROJECT_ROOT / value).is_file()]
    if missing:
        raise FileNotFoundError(f"缺少项目文件 {missing}")


def validate_prediction(path: Path) -> int:
    with np.load(path, allow_pickle=False) as content:
        required = {"ids", "labels", "hour_codes", "probabilities"}
        missing = sorted(required - set(content.files))
        if missing:
            raise ValueError(f"预测文件缺少字段 {path} {missing}")
        rows = int(content["probabilities"].shape[0])
        if any(int(content[name].shape[0]) != rows for name in required):
            raise ValueError(f"预测文件字段长度不一致 {path}")
        probabilities = np.asarray(content["probabilities"], dtype=np.float64)
        if not np.isfinite(probabilities).all():
            raise ValueError(f"预测概率包含非有限值 {path}")
        if np.any((probabilities <= 0.0) | (probabilities >= 1.0)):
            raise ValueError(f"预测概率越界 {path}")
        return rows


def validate_submission(path: Path) -> int:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        frame = pd.read_csv(stream)
    if list(frame.columns) != ["id", "click"]:
        raise ValueError(f"提交字段错误 {list(frame.columns)}")
    if len(frame) != EXPECTED_SUBMISSION_ROWS:
        raise ValueError(f"提交行数错误 {len(frame)}")
    probabilities = frame["click"].to_numpy(dtype=np.float64)
    if not np.isfinite(probabilities).all():
        raise ValueError("提交概率包含非有限值")
    if np.any((probabilities <= 0.0) | (probabilities >= 1.0)):
        raise ValueError("提交概率越界")
    return int(len(frame))


def main() -> int:
    require_files(RAW_FILES)
    require_files(MODEL_FILES)
    require_files(PREDICTION_FILES)
    require_files(SUBMISSION_PATHS)

    prediction_rows = 0
    for value in PREDICTION_FILES:
        prediction_rows += validate_prediction(PROJECT_ROOT / value)
    submission_rows = {
        value: validate_submission(PROJECT_ROOT / value)
        for value in SUBMISSION_PATHS
    }

    print(f"项目检查通过 验证预测共 {prediction_rows:,} 行")
    for value, rows in submission_rows.items():
        print(f"提交检查通过 {value} 共 {rows:,} 行")
    return 0


if __name__ == "__main__":
    sys.exit(main())

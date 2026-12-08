from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


BOOTSTRAP_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(BOOTSTRAP_PROJECT_ROOT) not in sys.path:
    # 直接运行脚本时补充项目根目录以便导入 src 包
    sys.path.insert(0, str(BOOTSTRAP_PROJECT_ROOT))

from src.core.evaluation import compute_prediction_metrics, write_metrics  # noqa: E402
from src.core.project import (  # noqa: E402
    DERIVED_TIME_FEATURE,
    PROJECT_ROOT,
    load_time_split,
    load_yaml,
    resolve_project_path,
)
from src.core.runtime import require_file, require_parent  # noqa: E402
from src.data.streaming_batches import (  # noqa: E402
    StreamResumeState,
    StreamingBatchReader,
)
from src.features.sparse_categorical import (  # noqa: E402
    StableFeatureHasher,
    sparse_matrix_bytes,
)
from src.features.cross_features import build_raw_hashed_crosses  # noqa: E402
from src.features.ftrl_historical import (  # noqa: E402
    FTRLHistoricalFeatureBuilder,
    HistoricalFeatureSpec,
    create_ftrl_historical_leakage_audit,
    load_or_build_historical_store,
    parse_historical_feature_spec,
)
from src.models.ftrl_proximal import FTRLProximal  # noqa: E402


DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "ftrl_1pct.yaml"


# 功能 解析 FTRL 基准和训练命令行参数
# 参数 无
# 返回 argparse.Namespace 命令行参数
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Avazu CTR 流式 FTRL 基准与正式训练",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="FTRL 实验配置路径",
    )
    parser.add_argument(
        "--mode",
        choices=["benchmark", "train"],
        required=True,
        help="benchmark 只估时 train 才正式训练",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="从配置中的检查点和恢复状态继续训练",
    )
    parser.add_argument(
        "--allow-long-run",
        action="store_true",
        help="用户安排训练时段后允许启动预计超过三十分钟的训练",
    )
    return parser.parse_args()


# 功能 检查 FTRL 训练配置的完整性与安全边界
# 参数 config FTRL 训练配置
# 返回 无
def validate_config(config: dict[str, Any]) -> None:
    required = {
        "experiment_id",
        "input_path",
        "time_split_config",
        "benchmark_path",
        "metrics_path",
        "checkpoint_path",
        "resume_state_path",
        "validation_prediction_path",
        "chunksize",
        "random_seed",
        "train_sample_fraction",
        "validation_sample_fraction",
        "hash_dimension",
        "features",
        "ftrl",
        "benchmark_source_chunks",
        "target_train_rows",
        "target_validation_rows",
        "target_total_rows",
        "duration_limit_minutes",
        "estimate_safety_factor",
        "checkpoint_interval_batches",
        "checkpoint_allowance_seconds",
    }
    missing = sorted(required - set(config))
    if missing:
        raise ValueError(f"FTRL 配置缺少字段 {missing}")
    positive_integer_fields = [
        "chunksize",
        "hash_dimension",
        "benchmark_source_chunks",
        "target_train_rows",
        "target_validation_rows",
        "target_total_rows",
        "checkpoint_interval_batches",
    ]
    for field in positive_integer_fields:
        if int(config[field]) <= 0:
            raise ValueError(f"{field} 必须大于零")
    for field in ["train_sample_fraction", "validation_sample_fraction"]:
        value = float(config[field])
        if not 0 < value <= 1:
            raise ValueError(f"{field} 必须在零到一之间")
    if float(config["duration_limit_minutes"]) <= 0:
        raise ValueError("duration_limit_minutes 必须大于零")
    if float(config["estimate_safety_factor"]) < 1:
        raise ValueError("estimate_safety_factor 不能小于一")
    if float(config["checkpoint_allowance_seconds"]) < 0:
        raise ValueError("checkpoint_allowance_seconds 不能为负数")
    training_epochs = int(config.get("training_epochs", 1))
    initial_completed_epochs = int(config.get("initial_completed_epochs", 0))
    alpha_decay = float(config.get("alpha_decay", 1.0))
    if training_epochs <= 0:
        raise ValueError("training_epochs 必须大于零")
    if not 0 < alpha_decay <= 1:
        raise ValueError("alpha_decay 必须大于零且不超过一")
    if not 0 <= initial_completed_epochs < training_epochs:
        raise ValueError(
            "initial_completed_epochs 必须大于等于零且小于 training_epochs"
        )
    if initial_completed_epochs > 0:
        for field in ["initial_checkpoint_path", "initial_model_samples_seen"]:
            if field not in config:
                raise ValueError(f"已有训练轮次时配置缺少字段 {field}")
        if int(config["initial_model_samples_seen"]) <= 0:
            raise ValueError("initial_model_samples_seen 必须大于零")
    features = list(config["features"])
    if not features or DERIVED_TIME_FEATURE not in features:
        raise ValueError(f"features 必须包含 {DERIVED_TIME_FEATURE}")
    if len(features) != len(set(features)):
        raise ValueError("features 包含重复字段")
    ftrl = dict(config["ftrl"])
    for key in [
        "alpha",
        "beta",
        "l1",
        "l2",
        "fit_intercept",
        "probability_clip",
        "state_dtype",
    ]:
        if key not in ftrl:
            raise ValueError(f"ftrl 配置缺少字段 {key}")
    cross_pairs = parse_cross_features(config)
    source_columns = {column for _, left, right in cross_pairs for column in (left, right)}
    if not source_columns.issubset(features):
        raise ValueError("交叉特征源字段必须来自基础 features")
    history_spec = parse_historical_feature_spec(config, PROJECT_ROOT)
    if history_spec is not None and not set(history_spec.columns).issubset(features):
        raise ValueError("历史统计字段必须来自基础 features")


# 功能 读取可选基础配置并合并当前实验覆盖项
# 参数 path 当前 FTRL 配置路径
# 返回 dict 合并后的完整配置
def load_ftrl_config(path: Path) -> dict[str, Any]:
    current = load_yaml(path)
    base_value = current.pop("base_config", None)
    if base_value is None:
        return current
    base_path = resolve_project_path(base_value)
    base = load_ftrl_config(base_path)
    merged = dict(base)
    for key, value in current.items():
        if key == "ftrl" and isinstance(value, dict):
            merged_ftrl = dict(base.get("ftrl", {}))
            merged_ftrl.update(value)
            merged[key] = merged_ftrl
        else:
            merged[key] = value
    return merged


# 功能 解析配置中的原始哈希交叉特征
# 参数 config FTRL 配置
# 返回 list 交叉名称和源字段
def parse_cross_features(config: dict[str, Any]) -> list[tuple[str, str, str]]:
    parsed: list[tuple[str, str, str]] = []
    for item in list(config.get("cross_features", [])):
        if not isinstance(item, dict):
            raise ValueError("cross_features 每项必须是字典")
        try:
            name = str(item["name"])
            left = str(item["left"])
            right = str(item["right"])
        except KeyError as error:
            raise ValueError("cross_features 缺少 name left 或 right") from error
        parsed.append((name, left, right))
    names = [name for name, _, _ in parsed]
    if len(names) != len(set(names)):
        raise ValueError("cross_features 名称不能重复")
    return parsed


# 功能 将配置交叉追加到当前流式基础特征批次
# 参数 frame 当前基础特征表
# 参数 cross_pairs 交叉名称和源字段
# 返回 pd.DataFrame FTRL 哈希输入表
def prepare_ftrl_features(
    frame,
    cross_pairs: list[tuple[str, str, str]],
    historical_builder: FTRLHistoricalFeatureBuilder | None = None,
    hour_codes: np.ndarray | None = None,
):
    parts = [frame.reset_index(drop=True)]
    if cross_pairs:
        parts.append(build_raw_hashed_crosses(frame, cross_pairs))
    if historical_builder is not None:
        if hour_codes is None:
            raise ValueError("历史统计特征需要样本时间编码")
        parts.append(historical_builder.transform(frame, hour_codes))
    return pd.concat(parts, axis=1) if len(parts) > 1 else parts[0]


# 功能 准备历史存储 特征构造器和自动泄漏审计
# 参数 config FTRL 配置
# 参数 input_path 原始训练数据
# 参数 boundaries 时间切分边界
# 返回 tuple 历史构造器 配置和运行信息
def prepare_historical_runtime(
    config: dict[str, Any],
    input_path: Path,
    boundaries,
) -> tuple[
    FTRLHistoricalFeatureBuilder | None,
    HistoricalFeatureSpec | None,
    dict[str, Any] | None,
]:
    spec = parse_historical_feature_spec(config, PROJECT_ROOT)
    if spec is None:
        return None, None, None
    store, preparation_seconds, cache_hit = load_or_build_historical_store(
        input_path=input_path,
        chunksize=int(config["chunksize"]),
        boundaries=boundaries,
        spec=spec,
    )
    validation_day = int(boundaries.validation_start_code) // 100
    audit = create_ftrl_historical_leakage_audit(
        store=store,
        validation_day=validation_day,
        rolling_window_days=spec.rolling_window_days,
        cold_start_prior=spec.cold_start_prior,
    )
    if not bool(audit["passed"]):
        raise RuntimeError("历史统计自动泄漏审计未通过")
    write_json_atomic(spec.leakage_audit_path, audit)
    runtime = {
        "variant": spec.variant,
        "columns": list(spec.columns),
        "output_columns": spec.output_columns(),
        "rolling_window_days": spec.rolling_window_days,
        "smoothing": spec.smoothing,
        "cold_start_prior": spec.cold_start_prior,
        "store_path": str(spec.store_path),
        "store_preparation_seconds": preparation_seconds,
        "store_cache_hit": cache_hit,
        "store_summary": store.summary(),
        "leakage_audit_path": str(spec.leakage_audit_path),
        "leakage_audit": audit,
    }
    return FTRLHistoricalFeatureBuilder(store, spec), spec, runtime


# 功能 计算影响模型结果和耗时估算的配置签名
# 参数 config FTRL 训练配置
# 返回 str SHA-256 配置签名
def config_signature(config: dict[str, Any]) -> str:
    relevant = {
        "input_path": str(resolve_project_path(config["input_path"])),
        "time_split_config": str(
            resolve_project_path(config["time_split_config"])
        ),
        "chunksize": int(config["chunksize"]),
        "random_seed": int(config["random_seed"]),
        "train_sample_fraction": float(config["train_sample_fraction"]),
        "validation_sample_fraction": float(
            config["validation_sample_fraction"]
        ),
        "hash_dimension": int(config["hash_dimension"]),
        "features": list(config["features"]),
        "ftrl": dict(config["ftrl"]),
    }
    schedule_fields = {
        "training_epochs",
        "alpha_decay",
        "initial_completed_epochs",
        "initial_checkpoint_path",
        "initial_model_samples_seen",
    }
    if schedule_fields.intersection(config):
        relevant.update(
            {
                "training_epochs": int(config.get("training_epochs", 1)),
                "alpha_decay": float(config.get("alpha_decay", 1.0)),
                "initial_completed_epochs": int(
                    config.get("initial_completed_epochs", 0)
                ),
                "initial_checkpoint_path": (
                    None
                    if config.get("initial_checkpoint_path") is None
                    else str(
                        resolve_project_path(config["initial_checkpoint_path"])
                    )
                ),
                "initial_model_samples_seen": (
                    None
                    if config.get("initial_model_samples_seen") is None
                    else int(config["initial_model_samples_seen"])
                ),
            }
        )
    cross_pairs = parse_cross_features(config)
    if cross_pairs:
        relevant["cross_features"] = [
            {"name": name, "left": left, "right": right}
            for name, left, right in cross_pairs
        ]
    history_spec = parse_historical_feature_spec(config, PROJECT_ROOT)
    if history_spec is not None:
        relevant["historical_features"] = {
            "variant": history_spec.variant,
            "columns": list(history_spec.columns),
            "groups": dict(history_spec.groups),
            "rolling_window_days": history_spec.rolling_window_days,
            "smoothing": history_spec.smoothing,
            "cold_start_prior": history_spec.cold_start_prior,
            "store_path": str(history_spec.store_path),
            "leakage_audit_path": str(history_spec.leakage_audit_path),
        }
    serialized = json.dumps(
        relevant,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


# 功能 根据配置创建未训练 FTRL 模型
# 参数 config FTRL 训练配置
# 返回 FTRLProximal 未训练模型
def build_model(config: dict[str, Any]) -> FTRLProximal:
    ftrl = dict(config["ftrl"])
    return FTRLProximal(
        dimension=int(config["hash_dimension"]),
        alpha=float(ftrl["alpha"]),
        beta=float(ftrl["beta"]),
        l1=float(ftrl["l1"]),
        l2=float(ftrl["l2"]),
        fit_intercept=bool(ftrl["fit_intercept"]),
        probability_clip=float(ftrl["probability_clip"]),
        state_dtype=str(ftrl["state_dtype"]),
    )


# 功能 生成每轮训练使用的学习率
# 参数 config FTRL 训练配置
# 返回 list 从第一轮到最后一轮的学习率
def build_alpha_schedule(config: dict[str, Any]) -> list[float]:
    initial_alpha = float(config["ftrl"]["alpha"])
    decay = float(config.get("alpha_decay", 1.0))
    epochs = int(config.get("training_epochs", 1))
    return [initial_alpha * decay**index for index in range(epochs)]


# 功能 原子写入 JSON 状态文件
# 参数 path 输出路径
# 参数 content 可序列化内容
# 返回 无
def write_json_atomic(path: Path, content: dict[str, Any]) -> None:
    resolved = require_parent(path)
    temporary = resolved.with_suffix(resolved.suffix + ".tmp")
    try:
        temporary.write_text(
            json.dumps(content, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(resolved)
    finally:
        if temporary.exists():
            temporary.unlink()


# 功能 从端到端短时实测估算训练和验证总耗时
# 参数 config FTRL 训练配置
# 参数 summary 流式读取累计统计
# 参数 prediction_seconds 在基准批次上的预测耗时
# 返回 dict 各阶段预计耗时
def estimate_durations(
    config: dict[str, Any],
    summary,
    prediction_seconds: float,
) -> dict[str, float | bool]:
    if summary.source_rows_processed <= 0 or summary.sampled_rows <= 0:
        raise ValueError("基准处理行数和抽样行数必须大于零")
    source_stage_seconds = summary.read_seconds + summary.filter_seconds
    train_sample_stage_seconds = (
        summary.prepare_seconds
        + summary.hash_seconds
        + summary.train_seconds
        + summary.release_seconds
    )
    source_seconds_per_row = source_stage_seconds / summary.source_rows_processed
    train_seconds_per_sample = train_sample_stage_seconds / summary.sampled_rows
    prediction_seconds_per_sample = prediction_seconds / summary.sampled_rows

    target_train_rows = int(config["target_train_rows"])
    target_validation_rows = int(config["target_validation_rows"])
    target_total_rows = int(config["target_total_rows"])
    train_sample_rows = (
        target_train_rows * float(config["train_sample_fraction"])
    )
    validation_sample_rows = (
        target_validation_rows * float(config["validation_sample_fraction"])
    )
    raw_train_seconds = (
        source_seconds_per_row * target_train_rows
        + train_seconds_per_sample * train_sample_rows
    )
    raw_validation_seconds = (
        source_seconds_per_row * target_total_rows
        + (
            summary.prepare_seconds / summary.sampled_rows
            + summary.hash_seconds / summary.sampled_rows
            + prediction_seconds_per_sample
        )
        * validation_sample_rows
    )
    remaining_training_epochs = (
        int(config.get("training_epochs", 1))
        - int(config.get("initial_completed_epochs", 0))
    )
    raw_all_training_seconds = raw_train_seconds * remaining_training_epochs
    checkpoint_allowance_seconds = (
        float(config["checkpoint_allowance_seconds"])
        * remaining_training_epochs
    )
    raw_total_seconds = (
        raw_all_training_seconds
        + raw_validation_seconds
        + checkpoint_allowance_seconds
    )
    safety_factor = float(config["estimate_safety_factor"])
    estimated_total_seconds = raw_total_seconds * safety_factor
    limit_seconds = float(config["duration_limit_minutes"]) * 60
    return {
        "source_seconds_per_row": source_seconds_per_row,
        "train_seconds_per_sample": train_seconds_per_sample,
        "prediction_seconds_per_sample": prediction_seconds_per_sample,
        "estimated_train_seconds_per_epoch": raw_train_seconds * safety_factor,
        "remaining_training_epochs": remaining_training_epochs,
        "estimated_train_seconds": raw_all_training_seconds * safety_factor,
        "estimated_validation_seconds": raw_validation_seconds * safety_factor,
        "checkpoint_allowance_seconds": checkpoint_allowance_seconds,
        "estimated_total_seconds": estimated_total_seconds,
        "estimated_total_minutes": estimated_total_seconds / 60,
        "duration_limit_minutes": float(config["duration_limit_minutes"]),
        "exceeds_duration_limit": estimated_total_seconds > limit_seconds,
    }


# 功能 执行有限源数据块的端到端 FTRL 基准
# 参数 config_path 配置路径
# 参数 config FTRL 训练配置
# 返回 dict 基准报告
def run_benchmark(
    config_path: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    input_path = require_file(
        resolve_project_path(config["input_path"]),
        "原始训练数据",
    )
    time_split_path = require_file(
        resolve_project_path(config["time_split_config"]),
        "时间切分配置",
    )
    _, boundaries = load_time_split(time_split_path)
    features = list(config["features"])
    cross_pairs = parse_cross_features(config)
    historical_builder, history_spec, historical_runtime = (
        prepare_historical_runtime(config, input_path, boundaries)
    )
    historical_names = [] if history_spec is None else history_spec.output_columns()
    model_features = [
        *features,
        *[name for name, _, _ in cross_pairs],
        *historical_names,
    ]
    hasher = StableFeatureHasher(model_features, int(config["hash_dimension"]))
    model = build_model(config)
    alpha_schedule = build_alpha_schedule(config)
    next_epoch_index = int(config.get("initial_completed_epochs", 0))
    model.set_alpha(alpha_schedule[next_epoch_index])
    prediction_seconds = 0.0
    expected_nonzero_values = 0
    actual_nonzero_values = 0

    reader = StreamingBatchReader(
        input_path=input_path,
        chunksize=int(config["chunksize"]),
        boundaries=boundaries,
        feature_columns=features,
        split="train",
        sample_fraction=float(config["train_sample_fraction"]),
        random_seed=int(config["random_seed"]),
        max_source_chunks=int(config["benchmark_source_chunks"]),
        require_time_sorted=True,
    )
    with reader:
        for batch in reader:
            hash_started_at = time.perf_counter()
            model_frame = prepare_ftrl_features(
                batch.features,
                cross_pairs,
                historical_builder,
                batch.hour_codes,
            )
            matrix = hasher.transform(model_frame)
            hash_seconds = time.perf_counter() - hash_started_at
            batch.metrics.record_hash(hash_seconds, sparse_matrix_bytes(matrix))
            expected_nonzero_values += len(model_frame) * len(model_features)
            actual_nonzero_values += int(matrix.nnz)

            train_started_at = time.perf_counter()
            model.partial_fit(matrix, batch.labels)
            batch.metrics.record_train(time.perf_counter() - train_started_at)

            prediction_started_at = time.perf_counter()
            predictions = model.predict_proba(matrix)
            prediction_seconds += time.perf_counter() - prediction_started_at
            if not np.isfinite(predictions).all():
                raise FloatingPointError("FTRL 基准预测包含非有限数值")
            del predictions
            del matrix
            batch.release()

    estimates = estimate_durations(config, reader.summary, prediction_seconds)
    report = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": "benchmark",
        "experiment_id": str(config["experiment_id"]),
        "config_path": str(config_path),
        "config_signature": config_signature(config),
        "scope": "有限源数据块端到端读取 特征准备 哈希 FTRL 更新和预测",
        "scan": reader.summary.to_dict(),
        "prediction_seconds": prediction_seconds,
        "model_state_bytes": model.state_bytes(),
        "training_schedule": {
            "training_epochs": int(config.get("training_epochs", 1)),
            "initial_completed_epochs": int(
                config.get("initial_completed_epochs", 0)
            ),
            "remaining_training_epochs": (
                int(config.get("training_epochs", 1))
                - int(config.get("initial_completed_epochs", 0))
            ),
            "alpha_schedule": alpha_schedule,
            "benchmark_alpha": model.alpha,
        },
        "feature_configuration": {
            "base_feature_count": len(features),
            "cross_features": [
                {"name": name, "left": left, "right": right}
                for name, left, right in cross_pairs
            ],
            "historical_features": historical_names,
            "total_feature_count": len(model_features),
            "expected_nonzero_values": expected_nonzero_values,
            "actual_nonzero_values": actual_nonzero_values,
            "within_row_hash_collision_count": (
                expected_nonzero_values - actual_nonzero_values
            ),
            "within_row_hash_collision_rate": (
                (expected_nonzero_values - actual_nonzero_values)
                / expected_nonzero_values
                if expected_nonzero_values > 0
                else 0.0
            ),
        },
        "historical_runtime": historical_runtime,
        "duration_estimate": estimates,
        "training": {
            "formal_training_started": False,
            "benchmark_rows_only": True,
        },
    }
    benchmark_path = resolve_project_path(config["benchmark_path"])
    write_json_atomic(benchmark_path, report)
    print(
        f"FTRL 基准完成 {reader.summary.source_rows_processed:,} 源数据行 "
        f"抽样 {reader.summary.sampled_rows:,} 行 "
        f"预计训练验证总耗时 {estimates['estimated_total_minutes']:.2f} 分钟",
        flush=True,
    )
    print(f"基准报告 {benchmark_path}", flush=True)
    return report


# 功能 读取基准报告并执行三十分钟启动保护
# 参数 config 当前训练配置
# 参数 allow_long_run 是否由用户允许长时间训练
# 返回 dict 已验证基准报告
def require_training_allowed(
    config: dict[str, Any],
    allow_long_run: bool,
) -> dict[str, Any]:
    benchmark_path = resolve_project_path(config["benchmark_path"])
    if not benchmark_path.is_file():
        raise RuntimeError(
            "正式训练前必须先运行 benchmark 模式生成耗时报告"
        )
    report = json.loads(benchmark_path.read_text(encoding="utf-8"))
    if report.get("config_signature") != config_signature(config):
        raise RuntimeError("基准报告与当前配置不一致 请重新运行 benchmark")
    estimate = dict(report["duration_estimate"])
    if bool(estimate["exceeds_duration_limit"]) and not allow_long_run:
        raise RuntimeError(
            "预计训练与验证总耗时超过 30 分钟 已拒绝启动 "
            "请安排训练时段后显式加入 --allow-long-run"
        )
    return report


# 功能 写入模型检查点和对应流式恢复边界
# 参数 model FTRL 模型
# 参数 checkpoint_path 模型检查点路径
# 参数 resume_path 恢复状态路径
# 参数 signature 配置签名
# 参数 resume_state 流式恢复状态 完整轮次结束时为空
# 参数 status 当前运行状态
# 参数 active_epoch 当前训练轮次 从一开始
# 参数 completed_epochs 已完成完整轮次数
# 返回 无
def save_training_state(
    model: FTRLProximal,
    checkpoint_path: Path,
    resume_path: Path,
    signature: str,
    resume_state: StreamResumeState | None,
    status: str,
    active_epoch: int,
    completed_epochs: int,
) -> None:
    model.save(checkpoint_path)
    write_json_atomic(
        resume_path,
        {
            "generated_at": datetime.now().astimezone().isoformat(
                timespec="seconds"
            ),
            "config_signature": signature,
            "status": status,
            "model_samples_seen": model.samples_seen,
            "active_epoch": active_epoch,
            "completed_epochs": completed_epochs,
            "current_alpha": model.alpha,
            "stream_resume_state": (
                None if resume_state is None else asdict(resume_state)
            ),
        },
    )


# 功能 读取模型检查点与配套数据恢复边界
# 参数 config FTRL 训练配置
# 返回 tuple 恢复模型 流式状态 当前轮次和已完成轮次
def load_training_state(
    config: dict[str, Any],
) -> tuple[FTRLProximal, StreamResumeState | None, int, int]:
    checkpoint_path = require_file(
        resolve_project_path(config["checkpoint_path"]),
        "FTRL 检查点",
    )
    resume_path = require_file(
        resolve_project_path(config["resume_state_path"]),
        "FTRL 恢复状态",
    )
    content = json.loads(resume_path.read_text(encoding="utf-8"))
    if content.get("config_signature") != config_signature(config):
        raise RuntimeError("恢复状态与当前配置不一致")
    model = FTRLProximal.load(checkpoint_path)
    raw_resume_state = content.get("stream_resume_state")
    resume_state = (
        None
        if raw_resume_state is None
        else StreamResumeState(**raw_resume_state)
    )
    if model.samples_seen != int(content["model_samples_seen"]):
        raise RuntimeError("模型检查点与数据恢复状态的样本边界不一致")
    completed_epochs = int(content.get("completed_epochs", 0))
    active_epoch = int(content.get("active_epoch", completed_epochs + 1))
    if resume_state is None:
        active_epoch = completed_epochs + 1
    return model, resume_state, active_epoch, completed_epochs


# 功能 校验已有检查点与当前特征空间和优化器参数兼容
# 参数 config 当前训练配置
# 参数 model 已加载模型
# 返回 无
def validate_model_compatibility(
    config: dict[str, Any],
    model: FTRLProximal,
) -> None:
    ftrl = dict(config["ftrl"])
    expected = {
        "dimension": int(config["hash_dimension"]),
        "beta": float(ftrl["beta"]),
        "l1": float(ftrl["l1"]),
        "l2": float(ftrl["l2"]),
        "fit_intercept": bool(ftrl["fit_intercept"]),
        "probability_clip": float(ftrl["probability_clip"]),
        "state_dtype": str(ftrl["state_dtype"]),
    }
    actual = {
        "dimension": model.dimension,
        "beta": model.beta,
        "l1": model.l1,
        "l2": model.l2,
        "fit_intercept": model.fit_intercept,
        "probability_clip": model.probability_clip,
        "state_dtype": model.state_dtype.name,
    }
    if actual != expected:
        raise RuntimeError(
            f"初始检查点与当前配置不兼容 expected={expected} actual={actual}"
        )


# 功能 加载已完成第一轮训练的模型作为衰减训练起点
# 参数 config 当前训练配置
# 返回 FTRLProximal 初始模型
def load_initial_model(config: dict[str, Any]) -> FTRLProximal:
    checkpoint_path = require_file(
        resolve_project_path(config["initial_checkpoint_path"]),
        "FTRL 初始检查点",
    )
    model = FTRLProximal.load(checkpoint_path)
    validate_model_compatibility(config, model)
    expected_samples = int(config["initial_model_samples_seen"])
    if model.samples_seen != expected_samples:
        raise RuntimeError(
            "初始检查点样本边界不一致 "
            f"expected={expected_samples} actual={model.samples_seen}"
        )
    return model


# 功能 执行完整训练 验证 产物保存和指标写入
# 参数 config_path 配置路径
# 参数 config FTRL 训练配置
# 参数 resume 是否继续已有训练
# 参数 allow_long_run 是否允许超过三十分钟
# 返回 dict 正式训练指标
def run_training(
    config_path: Path,
    config: dict[str, Any],
    resume: bool,
    allow_long_run: bool,
) -> dict[str, Any]:
    benchmark = require_training_allowed(config, allow_long_run)
    input_path = require_file(
        resolve_project_path(config["input_path"]),
        "原始训练数据",
    )
    time_split_path = require_file(
        resolve_project_path(config["time_split_config"]),
        "时间切分配置",
    )
    _, boundaries = load_time_split(time_split_path)
    checkpoint_path = resolve_project_path(config["checkpoint_path"])
    resume_path = resolve_project_path(config["resume_state_path"])
    signature = config_signature(config)

    if resume:
        model, resume_state, active_epoch, completed_epochs = (
            load_training_state(config)
        )
        validate_model_compatibility(config, model)
    else:
        if checkpoint_path.exists() or resume_path.exists():
            raise RuntimeError(
                "训练产物已经存在 如需继续请使用 --resume "
                "如需新实验请修改 experiment_id 和输出路径"
            )
        completed_epochs = int(config.get("initial_completed_epochs", 0))
        model = (
            load_initial_model(config)
            if completed_epochs > 0
            else build_model(config)
        )
        resume_state = None
        active_epoch = completed_epochs + 1

    features = list(config["features"])
    cross_pairs = parse_cross_features(config)
    historical_builder, history_spec, historical_runtime = (
        prepare_historical_runtime(config, input_path, boundaries)
    )
    historical_preparation_seconds = (
        0.0
        if historical_runtime is None
        else float(historical_runtime["store_preparation_seconds"])
    )
    historical_names = [] if history_spec is None else history_spec.output_columns()
    model_features = [
        *features,
        *[name for name, _, _ in cross_pairs],
        *historical_names,
    ]
    hasher = StableFeatureHasher(model_features, int(config["hash_dimension"]))
    checkpoint_interval = int(config["checkpoint_interval_batches"])
    training_epochs = int(config.get("training_epochs", 1))
    alpha_schedule = build_alpha_schedule(config)
    train_expected_nonzero_values = 0
    train_actual_nonzero_values = 0
    training_streams: list[dict[str, Any]] = []
    training_started_at = time.perf_counter()
    for epoch in range(active_epoch, training_epochs + 1):
        model.set_alpha(alpha_schedule[epoch - 1])
        epoch_resume_state = resume_state if epoch == active_epoch else None
        reader = StreamingBatchReader(
            input_path=input_path,
            chunksize=int(config["chunksize"]),
            boundaries=boundaries,
            feature_columns=features,
            split="train",
            sample_fraction=float(config["train_sample_fraction"]),
            random_seed=int(config["random_seed"]),
            resume_state=epoch_resume_state,
            require_time_sorted=True,
        )
        with reader:
            for batch in reader:
                hash_started_at = time.perf_counter()
                model_frame = prepare_ftrl_features(
                    batch.features,
                    cross_pairs,
                    historical_builder,
                    batch.hour_codes,
                )
                matrix = hasher.transform(model_frame)
                batch.metrics.record_hash(
                    time.perf_counter() - hash_started_at,
                    sparse_matrix_bytes(matrix),
                )
                train_expected_nonzero_values += (
                    len(model_frame) * len(model_features)
                )
                train_actual_nonzero_values += int(matrix.nnz)
                update_started_at = time.perf_counter()
                model.partial_fit(matrix, batch.labels)
                batch.metrics.record_train(
                    time.perf_counter() - update_started_at
                )
                del matrix

                if reader.summary.yielded_batches % checkpoint_interval == 0:
                    save_training_state(
                        model=model,
                        checkpoint_path=checkpoint_path,
                        resume_path=resume_path,
                        signature=signature,
                        resume_state=batch.resume_state,
                        status="running",
                        active_epoch=epoch,
                        completed_epochs=epoch - 1,
                    )
                batch.release()

        if reader.summary.last_resume_state is None:
            raise RuntimeError("正式训练没有产生可保存的恢复边界")
        completed_epochs = epoch
        training_streams.append(
            {
                "epoch": epoch,
                "alpha": model.alpha,
                "stream": reader.summary.to_dict(),
            }
        )
        save_training_state(
            model=model,
            checkpoint_path=checkpoint_path,
            resume_path=resume_path,
            signature=signature,
            resume_state=None,
            status="epoch_complete",
            active_epoch=epoch,
            completed_epochs=completed_epochs,
        )
        resume_state = None
    if completed_epochs != training_epochs:
        raise RuntimeError("训练轮数没有达到配置要求")
    save_training_state(
        model=model,
        checkpoint_path=checkpoint_path,
        resume_path=resume_path,
        signature=signature,
        resume_state=None,
        status="training_complete",
        active_epoch=training_epochs,
        completed_epochs=completed_epochs,
    )
    training_seconds = time.perf_counter() - training_started_at

    validation_labels: list[np.ndarray] = []
    validation_predictions: list[np.ndarray] = []
    validation_ids: list[np.ndarray] = []
    validation_hours: list[np.ndarray] = []
    validation_expected_nonzero_values = 0
    validation_actual_nonzero_values = 0
    validation_started_at = time.perf_counter()
    validation_reader = StreamingBatchReader(
        input_path=input_path,
        chunksize=int(config["chunksize"]),
        boundaries=boundaries,
        feature_columns=features,
        split="validation",
        sample_fraction=float(config["validation_sample_fraction"]),
        random_seed=int(config["random_seed"]),
        require_time_sorted=True,
        include_identifiers=True,
    )
    with validation_reader:
        for batch in validation_reader:
            hash_started_at = time.perf_counter()
            model_frame = prepare_ftrl_features(
                batch.features,
                cross_pairs,
                historical_builder,
                batch.hour_codes,
            )
            matrix = hasher.transform(model_frame)
            batch.metrics.record_hash(
                time.perf_counter() - hash_started_at,
                sparse_matrix_bytes(matrix),
            )
            validation_expected_nonzero_values += len(model_frame) * len(model_features)
            validation_actual_nonzero_values += int(matrix.nnz)
            predict_started_at = time.perf_counter()
            predictions = model.predict_proba(matrix)
            predict_seconds = time.perf_counter() - predict_started_at
            batch.metrics.record_train(predict_seconds)
            if batch.identifiers is None:
                raise RuntimeError("验证批次缺少样本 ID")
            validation_ids.append(batch.identifiers.copy())
            validation_hours.append(batch.hour_codes.copy())
            validation_labels.append(batch.labels.copy())
            validation_predictions.append(predictions.copy())
            del matrix
            batch.release()

    labels = np.concatenate(validation_labels)
    predictions = np.concatenate(validation_predictions)
    identifiers = np.concatenate(validation_ids)
    hour_codes = np.concatenate(validation_hours)
    if not (
        len(identifiers) == len(hour_codes) == len(labels) == len(predictions)
    ):
        raise RuntimeError("验证预测字段行数不一致")
    if not np.isfinite(predictions).all():
        raise FloatingPointError("验证预测包含非有限数值")
    if np.any(predictions <= 0) or np.any(predictions >= 1):
        raise ValueError("验证预测必须严格位于零和一之间")
    if np.any(hour_codes[1:] < hour_codes[:-1]):
        raise ValueError("验证预测时间顺序异常")
    unique_id_count = int(len(np.unique(identifiers)))
    prediction_path = require_parent(
        resolve_project_path(config["validation_prediction_path"])
    )
    with prediction_path.open("wb") as target:
        np.savez_compressed(
            target,
            ids=identifiers,
            hour_codes=hour_codes,
            labels=labels,
            probabilities=predictions,
        )
    validation_seconds = time.perf_counter() - validation_started_at
    metrics = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": "train",
        "experiment_id": str(config["experiment_id"]),
        "config_path": str(config_path),
        "config_signature": signature,
        "benchmark_duration_estimate": benchmark["duration_estimate"],
        "data": {
            "train_sample_fraction": float(config["train_sample_fraction"]),
            "train_sample_rows_this_run": sum(
                int(item["stream"]["sampled_rows"])
                for item in training_streams
            ),
            "train_samples_seen_total": model.samples_seen,
            "validation_sample_fraction": float(
                config["validation_sample_fraction"]
            ),
            "validation_sample_rows": len(labels),
            "validation_click_rate": float(labels.mean()),
        },
        "validation_metrics": compute_prediction_metrics(labels, predictions),
        "feature_configuration": {
            "base_feature_count": len(features),
            "cross_features": [
                {"name": name, "left": left, "right": right}
                for name, left, right in cross_pairs
            ],
            "historical_features": historical_names,
            "total_feature_count": len(model_features),
            "new_nonzero_values_per_row": (
                len(cross_pairs) + len(historical_names)
            ),
            "training_expected_nonzero_values": train_expected_nonzero_values,
            "training_actual_nonzero_values": train_actual_nonzero_values,
            "training_within_row_hash_collision_count": (
                train_expected_nonzero_values - train_actual_nonzero_values
            ),
            "training_within_row_hash_collision_rate": (
                (train_expected_nonzero_values - train_actual_nonzero_values)
                / train_expected_nonzero_values
                if train_expected_nonzero_values > 0
                else 0.0
            ),
            "validation_expected_nonzero_values": validation_expected_nonzero_values,
            "validation_actual_nonzero_values": validation_actual_nonzero_values,
        },
        "historical_runtime": historical_runtime,
        "validation_prediction_checks": {
            "row_count": int(len(predictions)),
            "unique_id_count": unique_id_count,
            "ids_are_unique": bool(unique_id_count == len(identifiers)),
            "time_is_nondecreasing": True,
            "non_finite_probability_count": 0,
            "minimum_probability": float(predictions.min()),
            "maximum_probability": float(predictions.max()),
            "mean_probability": float(predictions.mean()),
        },
        "unknown_category_handling": {
            "method": "stable_feature_hashing_without_vocabulary",
            "effective_unknown_cells": 0,
            "effective_unknown_ratio": 0.0,
            "interpretation": (
                "所有类别值均直接映射到固定哈希空间 "
                "零比例不表示验证日没有新类别"
            ),
        },
        "resources": {
            "historical_store_preparation_seconds": historical_preparation_seconds,
            "training_seconds": training_seconds,
            "validation_seconds": validation_seconds,
            "total_seconds": (
                historical_preparation_seconds
                + training_seconds
                + validation_seconds
            ),
            "training_streams": training_streams,
            "validation_stream": validation_reader.summary.to_dict(),
            "model_state_bytes": model.state_bytes(),
        },
        "training_schedule": {
            "training_epochs": training_epochs,
            "initial_completed_epochs": int(
                config.get("initial_completed_epochs", 0)
            ),
            "completed_epochs": completed_epochs,
            "alpha_schedule": alpha_schedule,
        },
        "artifacts": {
            "checkpoint_path": str(checkpoint_path),
            "resume_state_path": str(resume_path),
            "validation_prediction_path": str(prediction_path),
            "validation_prediction_size_bytes": prediction_path.stat().st_size,
            "historical_store_path": (
                None if history_spec is None else str(history_spec.store_path)
            ),
            "leakage_audit_path": (
                None
                if history_spec is None
                else str(history_spec.leakage_audit_path)
            ),
        },
    }
    metrics_path = resolve_project_path(config["metrics_path"])
    write_metrics(metrics_path, metrics)
    print(
        f"FTRL 训练完成 样本 {model.samples_seen:,} "
        f"验证 LogLoss {metrics['validation_metrics']['log_loss']:.6f}",
        flush=True,
    )
    print(f"训练指标 {metrics_path}", flush=True)
    return metrics


def main() -> None:
    args = parse_args()
    config_path = require_file(args.config.resolve(), "FTRL 配置")
    config = load_ftrl_config(config_path)
    validate_config(config)
    if args.mode == "benchmark":
        if args.resume or args.allow_long_run:
            raise ValueError("benchmark 模式不能使用 --resume 或 --allow-long-run")
        run_benchmark(config_path, config)
        return
    run_training(
        config_path=config_path,
        config=config,
        resume=bool(args.resume),
        allow_long_run=bool(args.allow_long_run),
    )


if __name__ == "__main__":
    main()


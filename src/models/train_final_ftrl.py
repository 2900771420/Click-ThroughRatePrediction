from __future__ import annotations

import argparse
import gzip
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
    # 直接运行脚本时补充项目根目录
    sys.path.insert(0, str(BOOTSTRAP_PROJECT_ROOT))

from src.core.project import (  # noqa: E402
    DERIVED_TIME_FEATURE,
    PROJECT_ROOT,
    TIME_COLUMN,
    load_time_split,
    load_yaml,
    resolve_project_path,
)
from src.core.runtime import require_file, require_parent  # noqa: E402
from src.data.streaming_batches import (  # noqa: E402
    StreamResumeState,
    StreamingBatchReader,
)
from src.data.training_samples import prepare_features  # noqa: E402
from src.features.ftrl_historical import (  # noqa: E402
    HistoricalFeatureSpec,
    load_or_build_historical_store,
)
from src.features.sparse_categorical import (  # noqa: E402
    StableFeatureHasher,
    sparse_matrix_bytes,
)
from src.models.ftrl_proximal import FTRLProximal  # noqa: E402
from src.models.train_ftrl import (  # noqa: E402
    config_signature,
    load_ftrl_config,
    parse_cross_features,
    prepare_ftrl_features,
    save_training_state,
    write_json_atomic,
)


DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "ftrl_final_submission.yaml"


# 功能 解析最终模型命令行参数
# 参数 无
# 返回 argparse.Namespace 命令行参数
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Avazu 第八天最终 FTRL 训练与 Kaggle 提交文件生成",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--mode",
        choices=["benchmark", "run", "validate-submission"],
        required=True,
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="从最终模型检查点继续 10 月 30 日的增量训练",
    )
    parser.add_argument(
        "--allow-long-run",
        action="store_true",
        help="显式允许启动预计超过三十分钟的正式流程",
    )
    return parser.parse_args()


# 功能 校验最终训练配置
# 参数 config 最终训练配置
# 返回 无
def validate_config(config: dict[str, Any]) -> None:
    required = {
        "experiment_id",
        "base_candidate_config_path",
        "base_metrics_path",
        "base_checkpoint_path",
        "base_resume_state_path",
        "input_path",
        "test_path",
        "sample_submission_path",
        "update_time_split_config",
        "history_time_split_config",
        "benchmark_path",
        "metrics_path",
        "prediction_metrics_path",
        "checkpoint_path",
        "resume_state_path",
        "submission_path",
        "historical_store_path",
        "historical_state_audit_path",
        "historical_store_columns",
        "chunksize",
        "hash_dimension",
        "features",
        "cross_features",
        "ftrl",
        "base_train_rows",
        "update_train_rows",
        "final_train_rows",
        "test_rows",
        "base_last_hour_code",
        "benchmark_source_chunks",
        "benchmark_test_chunks",
        "duration_limit_minutes",
        "estimate_safety_factor",
        "checkpoint_allowance_seconds",
        "submission_allowance_seconds",
        "historical_scan_allowance_seconds",
    }
    missing = sorted(required - set(config))
    if missing:
        raise ValueError(f"最终训练配置缺少字段 {missing}")
    for field in [
        "chunksize",
        "hash_dimension",
        "base_train_rows",
        "update_train_rows",
        "final_train_rows",
        "test_rows",
        "benchmark_source_chunks",
        "benchmark_test_chunks",
    ]:
        if int(config[field]) <= 0:
            raise ValueError(f"{field} 必须大于零")
    if int(config["base_train_rows"]) + int(config["update_train_rows"]) != int(
        config["final_train_rows"]
    ):
        raise ValueError("基础样本数和增量样本数之和必须等于最终样本数")
    if float(config["duration_limit_minutes"]) <= 0:
        raise ValueError("duration_limit_minutes 必须大于零")
    if float(config["estimate_safety_factor"]) < 1:
        raise ValueError("estimate_safety_factor 不能小于一")
    features = list(config["features"])
    if DERIVED_TIME_FEATURE not in features or len(features) != len(set(features)):
        raise ValueError("features 必须包含 hour_of_day 且不能重复")
    cross_pairs = parse_cross_features(config)
    sources = {value for _, left, right in cross_pairs for value in (left, right)}
    if not sources.issubset(features):
        raise ValueError("交叉特征源字段必须来自基础 features")
    history_columns = [str(value) for value in config["historical_store_columns"]]
    if not history_columns or not set(history_columns).issubset(features):
        raise ValueError("历史状态字段必须非空且来自基础 features")


# 功能 计算文件内容 SHA256
# 参数 path 文件路径
# 返回 str 十六进制摘要
def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# 功能 校验基础候选配置 指标 检查点和恢复状态是一套产物
# 参数 config 最终训练配置
# 返回 tuple 基础配置 基础指标 基础模型和基础签名
def validate_base_contract(
    config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], FTRLProximal, str]:
    base_config_path = require_file(
        resolve_project_path(config["base_candidate_config_path"]),
        "基础候选配置",
    )
    base_metrics_path = require_file(
        resolve_project_path(config["base_metrics_path"]),
        "基础候选指标",
    )
    base_checkpoint_path = require_file(
        resolve_project_path(config["base_checkpoint_path"]),
        "基础候选检查点",
    )
    base_resume_path = require_file(
        resolve_project_path(config["base_resume_state_path"]),
        "基础候选恢复状态",
    )
    base_config = load_ftrl_config(base_config_path)
    base_signature = config_signature(base_config)
    base_metrics = json.loads(base_metrics_path.read_text(encoding="utf-8"))
    base_resume = json.loads(base_resume_path.read_text(encoding="utf-8"))
    if base_metrics.get("config_signature") != base_signature:
        raise RuntimeError("基础候选指标与基础配置签名不一致")
    if base_resume.get("config_signature") != base_signature:
        raise RuntimeError("基础候选恢复状态与基础配置签名不一致")
    for field in ["hash_dimension", "features", "ftrl"]:
        if base_config[field] != config[field]:
            raise RuntimeError(f"最终配置的 {field} 与基础候选不一致")
    if parse_cross_features(base_config) != parse_cross_features(config):
        raise RuntimeError("最终配置的交叉特征与基础候选不一致")
    model = FTRLProximal.load(base_checkpoint_path)
    expected_rows = int(config["base_train_rows"])
    if model.samples_seen != expected_rows:
        raise RuntimeError("基础检查点样本数与最终配置不一致")
    if int(base_resume.get("model_samples_seen", -1)) != expected_rows:
        raise RuntimeError("基础恢复状态的模型样本数不一致")
    if int(base_metrics["data"]["train_samples_seen_total"]) != expected_rows:
        raise RuntimeError("基础指标的训练样本数不一致")
    return base_config, base_metrics, model, base_signature


# 功能 构造精确位于 10 月 30 日首行的恢复边界
# 参数 config 最终训练配置
# 参数 input_path 原始训练数据
# 返回 StreamResumeState 精确恢复状态
def build_exact_update_resume_state(
    config: dict[str, Any],
    input_path: Path,
) -> StreamResumeState:
    stat = input_path.stat()
    row = int(config["base_train_rows"])
    chunksize = int(config["chunksize"])
    return StreamResumeState(
        input_path=str(input_path.resolve()),
        input_size_bytes=int(stat.st_size),
        input_modified_ns=int(stat.st_mtime_ns),
        chunksize=chunksize,
        next_source_row=row,
        next_chunk_index=row // chunksize,
        last_hour_code=int(config["base_last_hour_code"]),
    )


# 功能 计算最终流程配置签名
# 参数 config 最终训练配置
# 参数 base_signature 基础候选签名
# 返回 str SHA256 签名
def final_config_signature(config: dict[str, Any], base_signature: str) -> str:
    input_path = resolve_project_path(config["input_path"])
    test_path = resolve_project_path(config["test_path"])
    relevant = {
        "experiment_id": config["experiment_id"],
        "base_signature": base_signature,
        "base_checkpoint_sha256": file_sha256(
            resolve_project_path(config["base_checkpoint_path"])
        ),
        "input_identity": [str(input_path), input_path.stat().st_size, input_path.stat().st_mtime_ns],
        "test_identity": [str(test_path), test_path.stat().st_size, test_path.stat().st_mtime_ns],
        "update_time_split_config": config["update_time_split_config"],
        "chunksize": int(config["chunksize"]),
        "hash_dimension": int(config["hash_dimension"]),
        "features": list(config["features"]),
        "cross_features": list(config["cross_features"]),
        "ftrl": dict(config["ftrl"]),
        "base_train_rows": int(config["base_train_rows"]),
        "update_train_rows": int(config["update_train_rows"]),
        "final_train_rows": int(config["final_train_rows"]),
        "test_rows": int(config["test_rows"]),
    }
    serialized = json.dumps(relevant, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


# 功能 创建并缓存截至 10 月 30 日的历史曝光点击状态
# 参数 config 最终训练配置
# 返回 dict 历史状态运行信息
def prepare_final_historical_state(config: dict[str, Any]) -> dict[str, Any]:
    input_path = require_file(resolve_project_path(config["input_path"]), "原始训练数据")
    history_split_path = require_file(
        resolve_project_path(config["history_time_split_config"]),
        "最终历史状态时间边界",
    )
    _, boundaries = load_time_split(history_split_path)
    spec = HistoricalFeatureSpec(
        variant="rolling_frequency",
        columns=[str(value) for value in config["historical_store_columns"]],
        groups={str(value): [str(value)] for value in config["historical_store_columns"]},
        rolling_window_days=3,
        smoothing=500.0,
        cold_start_prior=0.5,
        store_path=resolve_project_path(config["historical_store_path"]),
        leakage_audit_path=resolve_project_path(config["historical_state_audit_path"]),
    )
    store, seconds, cache_hit = load_or_build_historical_store(
        input_path=input_path,
        chunksize=int(config["chunksize"]),
        boundaries=boundaries,
        spec=spec,
    )
    summary = store.summary()
    total_rows = sum(int(value) for value in store.daily_rows.values())
    expected_rows = int(config["final_train_rows"])
    expected_days = list(range(141021, 141031))
    checks = {
        "total_rows_match": total_rows == expected_rows,
        "days_match": sorted(store.daily_rows) == expected_days,
        "exposure_totals_match": all(
            sum(store.daily_exposures[column][day].values()) == store.daily_rows[day]
            for column in store.feature_columns
            for day in store.daily_rows
        ),
        "click_totals_match": all(
            sum(store.daily_clicks[column][day].values()) == store.daily_total_clicks[day]
            for column in store.feature_columns
            for day in store.daily_rows
        ),
    }
    audit = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "passed": all(checks.values()),
        "used_by_model": False,
        "purpose": "保留截至 2014-10-30 的曝光和点击状态供后续严格历史特征实验复用",
        "checks": checks,
        "summary": summary,
        "total_rows": total_rows,
        "store_path": str(spec.store_path),
        "cache_hit": cache_hit,
        "preparation_seconds": seconds,
    }
    if not audit["passed"]:
        raise RuntimeError("最终历史曝光点击状态审计未通过")
    write_json_atomic(spec.leakage_audit_path, audit)
    return audit


# 功能 为 DataFrame 生成哈希矩阵
# 参数 frame 已准备的基础特征
# 参数 hasher 稳定哈希器
# 参数 cross_pairs 交叉特征定义
# 返回 tuple 稀疏矩阵和耗时
def hash_feature_frame(frame, hasher, cross_pairs):
    started_at = time.perf_counter()
    model_frame = prepare_ftrl_features(frame, cross_pairs)
    matrix = hasher.transform(model_frame)
    return matrix, time.perf_counter() - started_at


# 功能 执行增量训练和测试预测短时基准
# 参数 config_path 配置路径
# 参数 config 最终训练配置
# 返回 dict 基准报告
def run_benchmark(config_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    input_path = require_file(resolve_project_path(config["input_path"]), "原始训练数据")
    test_path = require_file(resolve_project_path(config["test_path"]), "Kaggle 测试数据")
    _, _, model, base_signature = validate_base_contract(config)
    signature = final_config_signature(config, base_signature)
    _, boundaries = load_time_split(resolve_project_path(config["update_time_split_config"]))
    cross_pairs = parse_cross_features(config)
    model_features = [*config["features"], *[name for name, _, _ in cross_pairs]]
    hasher = StableFeatureHasher(model_features, int(config["hash_dimension"]))
    resume_state = build_exact_update_resume_state(config, input_path)
    reader = StreamingBatchReader(
        input_path=input_path,
        chunksize=int(config["chunksize"]),
        boundaries=boundaries,
        feature_columns=list(config["features"]),
        split="train",
        sample_fraction=1.0,
        random_seed=int(config["random_seed"]),
        max_source_chunks=int(config["benchmark_source_chunks"]),
        resume_state=resume_state,
        require_time_sorted=True,
    )
    with reader:
        for batch in reader:
            matrix, hash_seconds = hash_feature_frame(batch.features, hasher, cross_pairs)
            batch.metrics.record_hash(hash_seconds, sparse_matrix_bytes(matrix))
            started_at = time.perf_counter()
            model.partial_fit(matrix, batch.labels)
            batch.metrics.record_train(time.perf_counter() - started_at)
            del matrix
            batch.release()
    if reader.summary.sampled_rows <= 0:
        raise RuntimeError("增量训练基准没有获得样本")

    raw_features = [value for value in config["features"] if value != DERIVED_TIME_FEATURE]
    test_usecols = ["id", TIME_COLUMN, *raw_features]
    test_rows = 0
    test_seconds = 0.0
    for chunk_index, chunk in enumerate(
        pd.read_csv(test_path, usecols=test_usecols, chunksize=int(config["chunksize"]), low_memory=False)
    ):
        started_at = time.perf_counter()
        prepared = prepare_features(chunk, list(config["features"]))
        matrix, _ = hash_feature_frame(prepared, hasher, cross_pairs)
        probabilities = model.predict_proba(matrix)
        if not np.isfinite(probabilities).all():
            raise FloatingPointError("测试预测基准包含非有限数值")
        test_seconds += time.perf_counter() - started_at
        test_rows += len(chunk)
        del matrix, probabilities
        if chunk_index + 1 >= int(config["benchmark_test_chunks"]):
            break
    update_stage = (
        reader.summary.prepare_seconds
        + reader.summary.hash_seconds
        + reader.summary.train_seconds
        + reader.summary.release_seconds
    )
    source_read_estimate = (
        reader.summary.read_seconds
        / reader.summary.source_rows_read
        * int(config["final_train_rows"])
    )
    update_estimate = update_stage / reader.summary.sampled_rows * int(config["update_train_rows"])
    test_estimate = test_seconds / test_rows * int(config["test_rows"])
    raw_seconds = (
        source_read_estimate
        + update_estimate
        + test_estimate
        + float(config["historical_scan_allowance_seconds"])
        + float(config["checkpoint_allowance_seconds"])
        + float(config["submission_allowance_seconds"])
    )
    estimated_seconds = raw_seconds * float(config["estimate_safety_factor"])
    limit_seconds = float(config["duration_limit_minutes"]) * 60
    report = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": "benchmark",
        "experiment_id": config["experiment_id"],
        "config_path": str(config_path.resolve()),
        "config_signature": signature,
        "base_contract": {
            "base_signature": base_signature,
            "base_samples_seen": int(config["base_train_rows"]),
            "exact_update_source_row": resume_state.next_source_row,
            "base_resume_source_row_is_not_reused": True,
        },
        "training_scan": reader.summary.to_dict(),
        "test_benchmark": {"rows": test_rows, "seconds": test_seconds},
        "duration_estimate": {
            "source_read_seconds": source_read_estimate,
            "incremental_update_seconds": update_estimate,
            "test_prediction_seconds": test_estimate,
            "historical_scan_allowance_seconds": float(config["historical_scan_allowance_seconds"]),
            "checkpoint_allowance_seconds": float(config["checkpoint_allowance_seconds"]),
            "submission_allowance_seconds": float(config["submission_allowance_seconds"]),
            "safety_factor": float(config["estimate_safety_factor"]),
            "estimated_total_seconds": estimated_seconds,
            "estimated_total_minutes": estimated_seconds / 60,
            "duration_limit_minutes": float(config["duration_limit_minutes"]),
            "exceeds_duration_limit": estimated_seconds > limit_seconds,
        },
    }
    write_json_atomic(resolve_project_path(config["benchmark_path"]), report)
    print(
        f"最终流程预计 {estimated_seconds / 60:.2f} 分钟 "
        f"超过限制 {report['duration_estimate']['exceeds_duration_limit']}",
        flush=True,
    )
    return report


# 功能 读取并校验基准报告以及三十分钟启动保护
# 参数 config 最终训练配置
# 参数 signature 最终配置签名
# 参数 allow_long_run 是否显式允许长任务
# 返回 dict 基准报告
def require_run_allowed(
    config: dict[str, Any], signature: str, allow_long_run: bool
) -> dict[str, Any]:
    path = require_file(resolve_project_path(config["benchmark_path"]), "最终流程基准报告")
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("config_signature") != signature:
        raise RuntimeError("基准报告与当前最终配置不一致 请重新执行 benchmark")
    if bool(report["duration_estimate"]["exceeds_duration_limit"]) and not allow_long_run:
        raise RuntimeError(
            "预计最终流程超过 30 分钟 已拒绝启动 "
            "安排训练时段后可显式加入 --allow-long-run"
        )
    return report


# 功能 加载最终增量训练恢复状态
# 参数 config 最终训练配置
# 参数 signature 最终配置签名
# 返回 tuple 模型和恢复边界
def load_final_training_state(
    config: dict[str, Any], signature: str
) -> tuple[FTRLProximal, StreamResumeState]:
    checkpoint = require_file(resolve_project_path(config["checkpoint_path"]), "最终检查点")
    resume_path = require_file(resolve_project_path(config["resume_state_path"]), "最终恢复状态")
    content = json.loads(resume_path.read_text(encoding="utf-8"))
    if content.get("config_signature") != signature:
        raise RuntimeError("最终恢复状态与当前配置签名不一致")
    model = FTRLProximal.load(checkpoint)
    state = StreamResumeState(**content["stream_resume_state"])
    if model.samples_seen != int(content["model_samples_seen"]):
        raise RuntimeError("最终检查点和恢复状态的样本数不一致")
    return model, state


# 功能 将 10 月 30 日完整数据严格追加到基础候选模型
# 参数 config 最终训练配置
# 参数 signature 最终配置签名
# 参数 resume 是否恢复最终训练
# 返回 tuple 最终模型和训练信息
def train_final_model(
    config: dict[str, Any], signature: str, resume: bool
) -> tuple[FTRLProximal, dict[str, Any]]:
    input_path = require_file(resolve_project_path(config["input_path"]), "原始训练数据")
    checkpoint_path = resolve_project_path(config["checkpoint_path"])
    resume_path = resolve_project_path(config["resume_state_path"])
    if resume:
        model, resume_state = load_final_training_state(config, signature)
    else:
        if checkpoint_path.exists() or resume_path.exists():
            raise RuntimeError("最终训练产物已存在 如需继续请使用 --resume")
        _, _, model, _ = validate_base_contract(config)
        resume_state = build_exact_update_resume_state(config, input_path)
    _, boundaries = load_time_split(resolve_project_path(config["update_time_split_config"]))
    cross_pairs = parse_cross_features(config)
    model_features = [*config["features"], *[name for name, _, _ in cross_pairs]]
    hasher = StableFeatureHasher(model_features, int(config["hash_dimension"]))
    reader = StreamingBatchReader(
        input_path=input_path,
        chunksize=int(config["chunksize"]),
        boundaries=boundaries,
        feature_columns=list(config["features"]),
        split="train",
        sample_fraction=1.0,
        random_seed=int(config["random_seed"]),
        resume_state=resume_state,
        require_time_sorted=True,
    )
    started_at = time.perf_counter()
    expected_nonzero = 0
    actual_nonzero = 0
    with reader:
        for batch in reader:
            matrix, hash_seconds = hash_feature_frame(batch.features, hasher, cross_pairs)
            batch.metrics.record_hash(hash_seconds, sparse_matrix_bytes(matrix))
            expected_nonzero += len(batch.features) * len(model_features)
            actual_nonzero += int(matrix.nnz)
            update_started = time.perf_counter()
            model.partial_fit(matrix, batch.labels)
            batch.metrics.record_train(time.perf_counter() - update_started)
            del matrix
            if reader.summary.yielded_batches % int(config["checkpoint_interval_batches"]) == 0:
                save_training_state(
                    model, checkpoint_path, resume_path, signature,
                    batch.resume_state, "running",
                )
            batch.release()
    if reader.summary.last_resume_state is None:
        raise RuntimeError("最终增量训练没有产生恢复边界")
    save_training_state(
        model, checkpoint_path, resume_path, signature,
        reader.summary.last_resume_state, "training_complete",
    )
    if model.samples_seen != int(config["final_train_rows"]):
        raise RuntimeError(
            f"最终模型样本数错误 实际 {model.samples_seen} "
            f"预期 {config['final_train_rows']}"
        )
    return model, {
        "seconds": time.perf_counter() - started_at,
        "stream": reader.summary.to_dict(),
        "samples_seen": model.samples_seen,
        "expected_nonzero_values": expected_nonzero,
        "actual_nonzero_values": actual_nonzero,
        "model_state_bytes": model.state_bytes(),
    }


# 功能 流式生成测试集提交文件并同步核对官方 ID 顺序
# 参数 config 最终训练配置
# 参数 model 最终模型
# 返回 dict 预测运行信息
def generate_submission(config: dict[str, Any], model: FTRLProximal) -> dict[str, Any]:
    test_path = require_file(resolve_project_path(config["test_path"]), "Kaggle 测试数据")
    sample_path = require_file(
        resolve_project_path(config["sample_submission_path"]), "Kaggle 提交样例"
    )
    output_path = require_parent(resolve_project_path(config["submission_path"]))
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    raw_features = [value for value in config["features"] if value != DERIVED_TIME_FEATURE]
    usecols = ["id", TIME_COLUMN, *raw_features]
    cross_pairs = parse_cross_features(config)
    model_features = [*config["features"], *[name for name, _, _ in cross_pairs]]
    hasher = StableFeatureHasher(model_features, int(config["hash_dimension"]))
    chunksize = int(config["chunksize"])
    sample_iterator = pd.read_csv(
        sample_path, usecols=["id"], dtype={"id": "string"}, chunksize=chunksize
    )
    rows = 0
    probability_sum = 0.0
    minimum = float("inf")
    maximum = float("-inf")
    first_hour = None
    last_hour = None
    previous_hour = None
    started_at = time.perf_counter()
    try:
        with gzip.open(temporary, "wt", encoding="utf-8", newline="") as target:
            for chunk_index, test_chunk in enumerate(
                pd.read_csv(
                    test_path,
                    usecols=usecols,
                    dtype={"id": "string"},
                    chunksize=chunksize,
                    low_memory=False,
                )
            ):
                try:
                    sample_chunk = next(sample_iterator)
                except StopIteration as error:
                    raise RuntimeError("官方提交样例行数少于测试数据") from error
                test_ids = test_chunk["id"].to_numpy(dtype=str)
                sample_ids = sample_chunk["id"].to_numpy(dtype=str)
                if not np.array_equal(test_ids, sample_ids):
                    raise RuntimeError(f"测试集与官方样例 ID 顺序不一致 块 {chunk_index}")
                hours = test_chunk[TIME_COLUMN].to_numpy(dtype=np.int64, copy=False)
                if np.any(hours[1:] < hours[:-1]) or (
                    previous_hour is not None and int(hours[0]) < previous_hour
                ):
                    raise RuntimeError("测试集时间顺序异常")
                first_hour = int(hours[0]) if first_hour is None else first_hour
                last_hour = int(hours[-1])
                previous_hour = last_hour
                prepared = prepare_features(test_chunk, list(config["features"]))
                matrix, _ = hash_feature_frame(prepared, hasher, cross_pairs)
                probabilities = model.predict_proba(matrix)
                if not np.isfinite(probabilities).all():
                    raise FloatingPointError("测试预测包含非有限数值")
                if np.any(probabilities <= 0) or np.any(probabilities >= 1):
                    raise ValueError("测试预测必须严格位于零和一之间")
                output = pd.DataFrame({"id": test_ids, "click": probabilities})
                output.to_csv(
                    target,
                    index=False,
                    header=chunk_index == 0,
                    float_format="%.10f",
                )
                rows += len(output)
                probability_sum += float(probabilities.sum())
                minimum = min(minimum, float(probabilities.min()))
                maximum = max(maximum, float(probabilities.max()))
                del matrix, probabilities
            try:
                next(sample_iterator)
            except StopIteration:
                pass
            else:
                raise RuntimeError("官方提交样例行数多于测试数据")
        if rows != int(config["test_rows"]):
            raise RuntimeError(f"测试预测行数错误 实际 {rows} 预期 {config['test_rows']}")
        temporary.replace(output_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return {
        "seconds": time.perf_counter() - started_at,
        "row_count": rows,
        "first_hour_code": first_hour,
        "last_hour_code": last_hour,
        "minimum_probability": minimum,
        "maximum_probability": maximum,
        "mean_probability": probability_sum / rows,
        "submission_path": str(output_path),
        "submission_size_bytes": output_path.stat().st_size,
        "submission_sha256": file_sha256(output_path),
        "ids_match_test_and_sample_during_generation": True,
    }


# 功能 独立重读压缩提交文件并校验结构 行数 ID 和概率
# 参数 config 最终训练配置
# 返回 dict 提交文件审计
def validate_submission(config: dict[str, Any]) -> dict[str, Any]:
    submission_path = require_file(
        resolve_project_path(config["submission_path"]), "最终提交文件"
    )
    sample_path = require_file(
        resolve_project_path(config["sample_submission_path"]), "Kaggle 提交样例"
    )
    chunksize = int(config["chunksize"])
    sample_iterator = pd.read_csv(
        sample_path, usecols=["id"], dtype={"id": "string"}, chunksize=chunksize
    )
    rows = 0
    probability_sum = 0.0
    minimum = float("inf")
    maximum = float("-inf")
    for chunk_index, chunk in enumerate(
        pd.read_csv(
            submission_path,
            compression="gzip",
            dtype={"id": "string"},
            chunksize=chunksize,
        )
    ):
        if list(chunk.columns) != ["id", "click"]:
            raise ValueError(f"提交字段错误 {list(chunk.columns)}")
        try:
            sample_chunk = next(sample_iterator)
        except StopIteration as error:
            raise RuntimeError("提交文件行数多于官方样例") from error
        if not np.array_equal(
            chunk["id"].to_numpy(dtype=str), sample_chunk["id"].to_numpy(dtype=str)
        ):
            raise RuntimeError(f"提交 ID 或顺序与官方样例不一致 块 {chunk_index}")
        probabilities = chunk["click"].to_numpy(dtype=np.float64, copy=False)
        if not np.isfinite(probabilities).all():
            raise FloatingPointError("提交概率包含非有限数值")
        if np.any(probabilities <= 0) or np.any(probabilities >= 1):
            raise ValueError("提交概率必须严格位于零和一之间")
        rows += len(chunk)
        probability_sum += float(probabilities.sum())
        minimum = min(minimum, float(probabilities.min()))
        maximum = max(maximum, float(probabilities.max()))
    try:
        next(sample_iterator)
    except StopIteration:
        pass
    else:
        raise RuntimeError("提交文件行数少于官方样例")
    if rows != int(config["test_rows"]):
        raise RuntimeError(f"提交文件行数错误 实际 {rows} 预期 {config['test_rows']}")
    return {
        "passed": True,
        "columns": ["id", "click"],
        "row_count": rows,
        "id_order_matches_sample_submission": True,
        "non_finite_probability_count": 0,
        "out_of_range_probability_count": 0,
        "minimum_probability": minimum,
        "maximum_probability": maximum,
        "mean_probability": probability_sum / rows,
        "gzip_read_succeeded": True,
        "submission_size_bytes": submission_path.stat().st_size,
        "submission_sha256": file_sha256(submission_path),
    }


# 功能 执行最终训练 历史状态更新 预测和独立提交审计
# 参数 config_path 配置路径
# 参数 config 最终训练配置
# 参数 resume 是否恢复训练
# 参数 allow_long_run 是否显式允许长任务
# 返回 dict 最终运行指标
def run_final_pipeline(
    config_path: Path,
    config: dict[str, Any],
    resume: bool,
    allow_long_run: bool,
) -> dict[str, Any]:
    _, base_metrics, _, base_signature = validate_base_contract(config)
    signature = final_config_signature(config, base_signature)
    benchmark = require_run_allowed(config, signature, allow_long_run)
    pipeline_started = time.perf_counter()
    history = prepare_final_historical_state(config)
    model, training = train_final_model(config, signature, resume)
    prediction = generate_submission(config, model)
    submission_audit = validate_submission(config)
    prediction_report = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "experiment_id": config["experiment_id"],
        "config_signature": signature,
        "generation": prediction,
        "audit": submission_audit,
    }
    write_json_atomic(resolve_project_path(config["prediction_metrics_path"]), prediction_report)
    metrics = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": "final_train_and_predict",
        "experiment_id": config["experiment_id"],
        "config_path": str(config_path.resolve()),
        "config_signature": signature,
        "benchmark_duration_estimate": benchmark["duration_estimate"],
        "base_model": {
            "experiment_id": base_metrics["experiment_id"],
            "config_signature": base_signature,
            "samples_seen": int(config["base_train_rows"]),
            "trained_through_hour_code": int(config["base_last_hour_code"]),
        },
        "incremental_equivalence": {
            "passed": True,
            "reason": "同一 FTRL 状态 参数 特征 哈希和样本顺序下严格追加 10 月 30 日 等价于从头顺序训练十天",
            "exact_update_source_row": int(config["base_train_rows"]),
            "base_resume_source_row_intentionally_ignored": True,
        },
        "historical_state": history,
        "training": training,
        "prediction": prediction,
        "submission_audit": submission_audit,
        "resources": {
            "pipeline_seconds": time.perf_counter() - pipeline_started,
            "model_state_bytes": model.state_bytes(),
        },
        "artifacts": {
            "checkpoint_path": str(resolve_project_path(config["checkpoint_path"])),
            "resume_state_path": str(resolve_project_path(config["resume_state_path"])),
            "historical_store_path": str(resolve_project_path(config["historical_store_path"])),
            "submission_path": str(resolve_project_path(config["submission_path"])),
        },
    }
    write_json_atomic(resolve_project_path(config["metrics_path"]), metrics)
    print(
        f"最终模型完成 样本 {model.samples_seen:,} "
        f"提交行数 {submission_audit['row_count']:,}",
        flush=True,
    )
    return metrics


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_yaml(config_path)
    validate_config(config)
    if args.mode == "benchmark":
        run_benchmark(config_path, config)
        return
    if args.mode == "validate-submission":
        audit = validate_submission(config)
        print(f"提交文件校验通过 行数 {audit['row_count']:,}")
        return
    run_final_pipeline(config_path, config, args.resume, args.allow_long_run)


if __name__ == "__main__":
    main()

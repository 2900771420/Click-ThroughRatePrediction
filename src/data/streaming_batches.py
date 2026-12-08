from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator, Literal

import numpy as np
import pandas as pd

from src.core.project import (
    DERIVED_TIME_FEATURE,
    ID_COLUMN,
    TARGET_COLUMN,
    TIME_COLUMN,
    TimeSplitBoundaries,
)
from src.core.resources import PeakMemoryMonitor
from src.data.training_samples import prepare_features, stable_sample_mask


SplitName = Literal["train", "validation"]


@dataclass(frozen=True)
class StreamResumeState:
    """流式扫描完成一个源数据块后的恢复边界"""

    input_path: str
    input_size_bytes: int
    input_modified_ns: int
    chunksize: int
    next_source_row: int
    next_chunk_index: int
    last_hour_code: int | None


@dataclass
class StreamBatchMetrics:
    """单个流式批次的耗时与内存指标"""

    read_seconds: float
    filter_seconds: float
    prepare_seconds: float
    source_frame_bytes: int
    prepared_batch_bytes: int
    rss_bytes_after_prepare: int
    hash_seconds: float = 0.0
    train_seconds: float = 0.0
    release_seconds: float = 0.0
    hash_matrix_bytes: int = 0

    # 功能 记录下游稳定哈希阶段的耗时和矩阵内存
    # 参数 seconds 哈希阶段耗时
    # 参数 matrix_bytes 哈希稀疏矩阵字节数
    # 返回 无
    def record_hash(self, seconds: float, matrix_bytes: int) -> None:
        if seconds < 0:
            raise ValueError("hash seconds 不能为负数")
        if matrix_bytes < 0:
            raise ValueError("hash matrix bytes 不能为负数")
        self.hash_seconds += float(seconds)
        self.hash_matrix_bytes = max(self.hash_matrix_bytes, int(matrix_bytes))

    # 功能 记录下游模型更新阶段耗时
    # 参数 seconds 模型更新耗时
    # 返回 无
    def record_train(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError("train seconds 不能为负数")
        self.train_seconds += float(seconds)


@dataclass
class StreamingBatch:
    """按源文件顺序产出的一个模型批次"""

    split: SplitName
    source_chunk_index: int
    source_start_row: int
    source_end_row: int
    features: pd.DataFrame
    labels: np.ndarray
    hour_codes: np.ndarray
    identifiers: np.ndarray | None
    metrics: StreamBatchMetrics
    resume_state: StreamResumeState
    released: bool = False

    # 功能 显式释放批次中的大对象并记录释放耗时
    # 参数 无
    # 返回 无
    def release(self) -> None:
        if self.released:
            return
        started_at = time.perf_counter()
        self.features = pd.DataFrame()
        self.labels = np.empty(0, dtype=np.int8)
        self.hour_codes = np.empty(0, dtype=np.int64)
        self.identifiers = None
        self.released = True
        self.metrics.release_seconds += time.perf_counter() - started_at


@dataclass
class StreamScanSummary:
    """一次流式扫描的累计统计"""

    split: SplitName
    source_rows_read: int = 0
    source_rows_skipped_for_resume: int = 0
    source_rows_processed: int = 0
    rows_in_split: int = 0
    rows_outside_split: int = 0
    sampled_rows: int = 0
    yielded_batches: int = 0
    read_seconds: float = 0.0
    filter_seconds: float = 0.0
    prepare_seconds: float = 0.0
    hash_seconds: float = 0.0
    train_seconds: float = 0.0
    release_seconds: float = 0.0
    wall_clock_seconds: float = 0.0
    start_rss_bytes: int = 0
    peak_rss_bytes: int = 0
    max_source_frame_bytes: int = 0
    max_prepared_batch_bytes: int = 0
    max_hash_matrix_bytes: int = 0
    first_hour_code: int | None = None
    last_hour_code: int | None = None
    stopped_at_split_end: bool = False
    stopped_at_chunk_limit: bool = False
    last_resume_state: StreamResumeState | None = None

    # 功能 将扫描统计转换为可写入 JSON 的字典
    # 参数 无
    # 返回 dict 扫描统计字典
    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        if self.source_rows_processed > 0 and self.wall_clock_seconds > 0:
            result["processed_rows_per_second"] = (
                self.source_rows_processed / self.wall_clock_seconds
            )
        else:
            result["processed_rows_per_second"] = 0.0
        return result


# 功能 根据有限规模实测结果估算目标规模耗时
# 参数 observed_rows 已完成处理的行数
# 参数 observed_seconds 已完成处理的耗时
# 参数 target_rows 目标处理行数
# 参数 passes 目标数据遍历轮数
# 参数 safety_factor 保守放大系数
# 返回 float 预计总耗时秒数
def estimate_stream_duration_seconds(
    observed_rows: int,
    observed_seconds: float,
    target_rows: int,
    passes: int = 1,
    safety_factor: float = 1.0,
) -> float:
    if observed_rows <= 0:
        raise ValueError("observed_rows 必须大于零")
    if observed_seconds <= 0:
        raise ValueError("observed_seconds 必须大于零")
    if target_rows <= 0:
        raise ValueError("target_rows 必须大于零")
    if passes <= 0:
        raise ValueError("passes 必须大于零")
    if safety_factor < 1:
        raise ValueError("safety_factor 不能小于一")
    seconds_per_row = observed_seconds / observed_rows
    return float(seconds_per_row * target_rows * passes * safety_factor)


class StreamingBatchReader:
    """按时间窗口逐块读取并立即产出模型输入"""

    def __init__(
        self,
        input_path: Path,
        chunksize: int,
        boundaries: TimeSplitBoundaries,
        feature_columns: list[str],
        split: SplitName = "train",
        sample_fraction: float = 1.0,
        random_seed: int = 0,
        max_source_chunks: int | None = None,
        resume_state: StreamResumeState | None = None,
        require_time_sorted: bool = True,
        include_identifiers: bool = False,
    ) -> None:
        if chunksize <= 0:
            raise ValueError("chunksize 必须大于零")
        if split not in {"train", "validation"}:
            raise ValueError("split 必须是 train 或 validation")
        if not feature_columns:
            raise ValueError("feature_columns 不能为空")
        if len(feature_columns) != len(set(feature_columns)):
            raise ValueError("feature_columns 包含重复字段")
        if not 0 < sample_fraction <= 1:
            raise ValueError("sample_fraction 必须在零到一之间")
        if max_source_chunks is not None and max_source_chunks <= 0:
            raise ValueError("max_source_chunks 必须大于零")

        self.input_path = input_path.resolve()
        if not self.input_path.is_file():
            raise FileNotFoundError(f"输入数据不存在 {self.input_path}")
        self.chunksize = int(chunksize)
        self.boundaries = boundaries
        self.feature_columns = list(feature_columns)
        self.split = split
        self.sample_fraction = float(sample_fraction)
        self.random_seed = int(random_seed)
        self.max_source_chunks = max_source_chunks
        self.resume_state = resume_state
        self.require_time_sorted = bool(require_time_sorted)
        self.include_identifiers = bool(include_identifiers)

        stat = self.input_path.stat()
        self._input_size_bytes = int(stat.st_size)
        self._input_modified_ns = int(stat.st_mtime_ns)
        self._validate_resume_state()

        self.summary = StreamScanSummary(split=split)
        self._monitor = PeakMemoryMonitor()
        self._started_at = 0.0
        self._active = False
        self._iteration_started = False

    # 功能 校验恢复状态仍然对应同一份输入文件和批量大小
    # 参数 无
    # 返回 无
    def _validate_resume_state(self) -> None:
        state = self.resume_state
        if state is None:
            return
        if Path(state.input_path).resolve() != self.input_path:
            raise ValueError("恢复状态的输入路径与当前输入不一致")
        if state.input_size_bytes != self._input_size_bytes:
            raise ValueError("恢复状态的输入文件大小与当前输入不一致")
        if state.input_modified_ns != self._input_modified_ns:
            raise ValueError("恢复状态的输入文件修改时间与当前输入不一致")
        if state.chunksize != self.chunksize:
            raise ValueError("恢复状态的 chunksize 与当前配置不一致")
        if state.next_source_row < 0 or state.next_chunk_index < 0:
            raise ValueError("恢复状态的源数据边界不能为负数")

    # 功能 启动本次扫描的峰值内存监控
    # 参数 无
    # 返回 StreamingBatchReader 当前读取器
    def __enter__(self) -> StreamingBatchReader:
        if self._active:
            raise RuntimeError("流式读取器已经启动")
        self._active = True
        self._started_at = time.perf_counter()
        self._monitor.start()
        self.summary.start_rss_bytes = self._monitor.start_rss_bytes
        return self

    # 功能 停止资源监控并完成扫描统计
    # 参数 exc_type 异常类型
    # 参数 exc_value 异常对象
    # 参数 traceback 异常堆栈
    # 返回 bool 不屏蔽异常
    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        if self._active:
            self._monitor.stop()
            self.summary.peak_rss_bytes = self._monitor.peak_rss_bytes
            self.summary.wall_clock_seconds = time.perf_counter() - self._started_at
            self._active = False
        return False

    # 功能 返回当前切分的开始和结束小时编码
    # 参数 无
    # 返回 tuple 开始编码和结束编码
    def _split_bounds(self) -> tuple[int, int]:
        if self.split == "train":
            return (
                self.boundaries.train_start_code,
                self.boundaries.train_end_code,
            )
        return (
            self.boundaries.validation_start_code,
            self.boundaries.validation_end_code,
        )

    # 功能 构造当前源数据块完成后的恢复状态
    # 参数 next_source_row 下一源数据行位置
    # 参数 next_chunk_index 下一源数据块编号
    # 参数 last_hour_code 当前已处理的最后时间编码
    # 返回 StreamResumeState 恢复状态
    def _build_resume_state(
        self,
        next_source_row: int,
        next_chunk_index: int,
        last_hour_code: int | None,
    ) -> StreamResumeState:
        return StreamResumeState(
            input_path=str(self.input_path),
            input_size_bytes=self._input_size_bytes,
            input_modified_ns=self._input_modified_ns,
            chunksize=self.chunksize,
            next_source_row=next_source_row,
            next_chunk_index=next_chunk_index,
            last_hour_code=last_hour_code,
        )

    # 功能 按源文件顺序迭代当前时间切分中的模型批次
    # 参数 无
    # 返回 Iterator 流式模型批次
    def __iter__(self) -> Iterator[StreamingBatch]:
        if not self._active:
            raise RuntimeError("StreamingBatchReader 必须在 with 语句中使用")
        if self._iteration_started:
            raise RuntimeError("同一个 StreamingBatchReader 只能迭代一次")
        self._iteration_started = True
        return self._iter_batches()

    # 功能 执行流式读取 过滤 特征准备和批次释放
    # 参数 无
    # 返回 Iterator 流式模型批次
    def _iter_batches(self) -> Iterator[StreamingBatch]:
        raw_feature_columns = [
            column
            for column in self.feature_columns
            if column != DERIVED_TIME_FEATURE
        ]
        usecols = list(
            dict.fromkeys(
                [ID_COLUMN, TARGET_COLUMN, TIME_COLUMN, *raw_feature_columns]
            )
        )
        split_start, split_end = self._split_bounds()
        resume_row = (
            self.resume_state.next_source_row if self.resume_state is not None else 0
        )
        previous_hour = (
            self.resume_state.last_hour_code if self.resume_state is not None else None
        )
        source_row_cursor = 0
        processed_chunks = 0

        csv_reader = pd.read_csv(
            self.input_path,
            usecols=usecols,
            chunksize=self.chunksize,
            compression="infer",
            low_memory=False,
        )
        source_iterator = iter(csv_reader)
        source_chunk_index = 0

        while True:
            read_started_at = time.perf_counter()
            try:
                source_chunk = next(source_iterator)
            except StopIteration:
                break
            read_seconds = time.perf_counter() - read_started_at
            source_start_row = source_row_cursor
            source_end_row = source_start_row + len(source_chunk)
            source_row_cursor = source_end_row
            self.summary.source_rows_read += len(source_chunk)
            self.summary.read_seconds += read_seconds

            if source_end_row <= resume_row:
                self.summary.source_rows_skipped_for_resume += len(source_chunk)
                source_chunk_index += 1
                continue
            if source_start_row < resume_row:
                skipped_rows = resume_row - source_start_row
                self.summary.source_rows_skipped_for_resume += skipped_rows
                source_chunk = source_chunk.iloc[skipped_rows:]
                source_start_row = resume_row

            filter_started_at = time.perf_counter()
            hour_codes = source_chunk[TIME_COLUMN].to_numpy(
                dtype=np.int64,
                copy=False,
            )
            if hour_codes.size == 0:
                source_chunk_index += 1
                continue
            if self.require_time_sorted:
                if np.any(hour_codes[1:] < hour_codes[:-1]):
                    raise ValueError(
                        f"源数据块 {source_chunk_index} 内部未按时间排序"
                    )
                if previous_hour is not None and int(hour_codes[0]) < previous_hour:
                    raise ValueError(
                        f"源数据块 {source_chunk_index} 与前一块时间顺序冲突"
                    )

            if self.summary.first_hour_code is None:
                self.summary.first_hour_code = int(hour_codes[0])
            self.summary.last_hour_code = int(hour_codes[-1])
            previous_hour = int(hour_codes[-1])

            if self.require_time_sorted and int(hour_codes[0]) >= split_end:
                self.summary.stopped_at_split_end = True
                break

            split_mask = (hour_codes >= split_start) & (hour_codes < split_end)
            rows_in_split = int(split_mask.sum())
            self.summary.source_rows_processed += len(source_chunk)
            self.summary.rows_in_split += rows_in_split
            self.summary.rows_outside_split += len(source_chunk) - rows_in_split
            filter_seconds = time.perf_counter() - filter_started_at
            self.summary.filter_seconds += filter_seconds
            processed_chunks += 1

            resume_state = self._build_resume_state(
                next_source_row=source_end_row,
                next_chunk_index=source_chunk_index + 1,
                last_hour_code=previous_hour,
            )
            self.summary.last_resume_state = resume_state

            if rows_in_split > 0:
                prepare_started_at = time.perf_counter()
                selected = source_chunk.loc[split_mask]
                if self.sample_fraction < 1:
                    sample_mask = stable_sample_mask(
                        selected[ID_COLUMN],
                        fraction=self.sample_fraction,
                        seed=self.random_seed,
                    )
                    selected = selected.loc[sample_mask]

                if not selected.empty:
                    features = prepare_features(selected, self.feature_columns)
                    labels = selected[TARGET_COLUMN].to_numpy(
                        dtype=np.int8,
                        copy=True,
                    )
                    selected_hours = selected[TIME_COLUMN].to_numpy(
                        dtype=np.int64,
                        copy=True,
                    )
                    identifiers = (
                        selected[ID_COLUMN].to_numpy(
                            dtype=np.uint64,
                            copy=True,
                        )
                        if self.include_identifiers
                        else None
                    )
                    source_frame_bytes = int(
                        source_chunk.memory_usage(index=True, deep=True).sum()
                    )
                    prepared_batch_bytes = int(
                        features.memory_usage(index=True, deep=True).sum()
                        + labels.nbytes
                        + selected_hours.nbytes
                        + (0 if identifiers is None else identifiers.nbytes)
                    )
                    prepare_seconds = time.perf_counter() - prepare_started_at
                    current_rss = self._monitor.process.memory_info().rss
                    metrics = StreamBatchMetrics(
                        read_seconds=read_seconds,
                        filter_seconds=filter_seconds,
                        prepare_seconds=prepare_seconds,
                        source_frame_bytes=source_frame_bytes,
                        prepared_batch_bytes=prepared_batch_bytes,
                        rss_bytes_after_prepare=current_rss,
                    )
                    batch = StreamingBatch(
                        split=self.split,
                        source_chunk_index=source_chunk_index,
                        source_start_row=source_start_row,
                        source_end_row=source_end_row,
                        features=features,
                        labels=labels,
                        hour_codes=selected_hours,
                        identifiers=identifiers,
                        metrics=metrics,
                        resume_state=resume_state,
                    )
                    self.summary.sampled_rows += len(labels)
                    self.summary.yielded_batches += 1
                    self.summary.prepare_seconds += prepare_seconds
                    self.summary.max_source_frame_bytes = max(
                        self.summary.max_source_frame_bytes,
                        source_frame_bytes,
                    )
                    self.summary.max_prepared_batch_bytes = max(
                        self.summary.max_prepared_batch_bytes,
                        prepared_batch_bytes,
                    )
                    try:
                        yield batch
                    finally:
                        if not batch.released:
                            batch.release()
                        self.summary.hash_seconds += batch.metrics.hash_seconds
                        self.summary.train_seconds += batch.metrics.train_seconds
                        self.summary.release_seconds += batch.metrics.release_seconds
                        self.summary.max_hash_matrix_bytes = max(
                            self.summary.max_hash_matrix_bytes,
                            batch.metrics.hash_matrix_bytes,
                        )

            if (
                self.max_source_chunks is not None
                and processed_chunks >= self.max_source_chunks
            ):
                self.summary.stopped_at_chunk_limit = True
                break
            source_chunk_index += 1


from __future__ import annotations

import threading

import psutil


class PeakMemoryMonitor:
    """在后台线程中采样当前进程常驻内存"""

    def __init__(self, interval_seconds: float = 0.1) -> None:
        if interval_seconds <= 0:
            raise ValueError("interval_seconds 必须大于零")
        self.interval_seconds = interval_seconds
        self.process = psutil.Process()
        self.start_rss_bytes = self.process.memory_info().rss
        self.peak_rss_bytes = self.start_rss_bytes
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)

    # 功能 持续采样并更新峰值常驻内存
    # 参数 无
    # 返回 无
    def _sample(self) -> None:
        while not self._stop_event.is_set():
            current_rss = self.process.memory_info().rss
            self.peak_rss_bytes = max(self.peak_rss_bytes, current_rss)
            self._stop_event.wait(self.interval_seconds)

    # 功能 启动后台内存采样
    # 参数 无
    # 返回 无
    def start(self) -> None:
        self._thread.start()

    # 功能 停止采样并记录最终内存
    # 参数 无
    # 返回 无
    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join()
        current_rss = self.process.memory_info().rss
        self.peak_rss_bytes = max(self.peak_rss_bytes, current_rss)


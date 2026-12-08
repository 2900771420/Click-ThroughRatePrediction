from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ID_COLUMN = "id"
TARGET_COLUMN = "click"
TIME_COLUMN = "hour"
DERIVED_TIME_FEATURE = "hour_of_day"


@dataclass(frozen=True)
class TimeSplitBoundaries:
    """统一的训练和验证时间边界"""

    train_start_code: int
    train_end_code: int
    validation_start_code: int
    validation_end_code: int


# 功能 将配置中的路径转换为项目内绝对路径
# 参数 value 相对或绝对路径
# 返回 Path 规范化绝对路径
def resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path.resolve()
    return (PROJECT_ROOT / path).resolve()


# 功能 读取 YAML 配置并检查根节点类型
# 参数 path YAML 配置路径
# 返回 dict 配置字典
def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在 {path}")
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(content, dict):
        raise ValueError(f"配置文件根节点必须是字典 {path}")
    return content


# 功能 将 ISO 时间文本转换为 Avazu 小时编码
# 参数 value ISO 格式时间文本
# 返回 int yymmddHH 格式小时编码
def parse_iso_hour(value: str) -> int:
    timestamp = datetime.fromisoformat(value)
    return int(timestamp.strftime("%y%m%d%H"))


# 功能 从统一配置构造训练和验证时间边界
# 参数 config 时间切分配置
# 返回 TimeSplitBoundaries 数值时间边界
def parse_time_split_boundaries(
    config: dict[str, Any],
) -> TimeSplitBoundaries:
    try:
        boundaries = TimeSplitBoundaries(
            train_start_code=parse_iso_hour(
                config["train"]["start_inclusive"]
            ),
            train_end_code=parse_iso_hour(
                config["train"]["end_exclusive"]
            ),
            validation_start_code=parse_iso_hour(
                config["validation"]["start_inclusive"]
            ),
            validation_end_code=parse_iso_hour(
                config["validation"]["end_exclusive"]
            ),
        )
    except (KeyError, TypeError) as error:
        raise ValueError("时间切分配置缺少训练或验证边界") from error

    if not (
        boundaries.train_start_code < boundaries.train_end_code
        <= boundaries.validation_start_code
        < boundaries.validation_end_code
    ):
        raise ValueError("训练和验证时间边界顺序非法")
    return boundaries


# 功能 读取时间配置并同时返回原始配置和数值边界
# 参数 path 时间切分配置路径
# 返回 tuple 原始配置和时间边界
def load_time_split(
    path: Path,
) -> tuple[dict[str, Any], TimeSplitBoundaries]:
    config = load_yaml(path)
    return config, parse_time_split_boundaries(config)


from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.project import resolve_project_path  # noqa: E402
from src.core.runtime import require_file, require_parent  # noqa: E402
from src.models.ftrl_proximal import FTRLProximal  # noqa: E402
from src.models.train_final_ftrl import generate_submission  # noqa: E402
from src.models.train_ftrl import load_ftrl_config  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="使用现有 FTRL 检查点生成 Avazu 测试集预测",
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--test-path", type=Path, default=Path("data/raw/test.gz"))
    parser.add_argument(
        "--sample-submission-path",
        type=Path,
        default=Path("data/raw/sampleSubmission.gz"),
    )
    parser.add_argument("--test-rows", type=int, default=4_577_464)
    return parser.parse_args()


# 功能 将训练配置补充为只读测试预测配置
# 参数 config 已合并的 FTRL 训练配置
# 参数 args 命令行输入输出路径
# 返回 dict 可传给统一提交生成器的配置
def build_prediction_config(
    config: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    required = {"features", "hash_dimension", "chunksize"}
    missing = sorted(required - set(config))
    if missing:
        raise ValueError(f"FTRL 配置缺少预测字段 {missing}")
    if args.test_rows <= 0:
        raise ValueError("test_rows 必须大于零")

    prediction_config = dict(config)
    prediction_config.update(
        {
            "test_path": str(args.test_path),
            "sample_submission_path": str(args.sample_submission_path),
            "submission_path": str(args.output),
            "test_rows": int(args.test_rows),
        }
    )
    return prediction_config


# 功能 优先将项目内路径记录为可迁移相对路径
# 参数 path 输入路径
# 返回 str 项目内相对路径或项目外绝对路径
def portable_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(resolved)


def main() -> None:
    args = parse_args()
    config_path = require_file(args.config.resolve(), "FTRL 配置")
    checkpoint_path = require_file(args.checkpoint.resolve(), "FTRL 检查点")
    config = load_ftrl_config(config_path)
    prediction_config = build_prediction_config(config, args)

    model = FTRLProximal.load(checkpoint_path)
    if model.dimension != int(config["hash_dimension"]):
        raise ValueError("检查点哈希维度与配置不一致")

    metrics = generate_submission(prediction_config, model)
    metrics["submission_path"] = portable_path(Path(metrics["submission_path"]))
    metrics.update(
        {
            "config_path": portable_path(config_path),
            "checkpoint_path": portable_path(checkpoint_path),
            "model_samples_seen": int(model.samples_seen),
        }
    )
    metrics_path = require_parent(resolve_project_path(args.metrics))
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"FTRL 测试预测完成 行数 {metrics['row_count']:,}")
    print(f"提交文件 {metrics['submission_path']}")


if __name__ == "__main__":
    main()

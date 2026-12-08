from pathlib import Path

from src.core.project import load_time_split
from src.models.train_ftrl import (
    config_signature,
    load_ftrl_config,
    validate_config,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CASES = [
    (
        "configs/ftrl_rolling_validate_20141027.yaml",
        14102700,
        14102800,
        23865189,
        3225010,
    ),
    (
        "configs/ftrl_rolling_validate_20141028.yaml",
        14102800,
        14102900,
        27090199,
        5287222,
    ),
    (
        "configs/ftrl_rolling_validate_20141029.yaml",
        14102900,
        14103000,
        32377421,
        3832608,
    ),
]


def test_day07_rolling_configs_have_exact_daily_boundaries_and_rows() -> None:
    signatures: set[str] = set()
    for relative_path, validation_start, validation_end, train_rows, val_rows in CASES:
        config = load_ftrl_config((PROJECT_ROOT / relative_path).resolve())
        validate_config(config)
        _, boundaries = load_time_split(
            (PROJECT_ROOT / config["time_split_config"]).resolve()
        )

        assert boundaries.train_start_code == 14102100
        assert boundaries.train_end_code == validation_start
        assert boundaries.validation_start_code == validation_start
        assert boundaries.validation_end_code == validation_end
        assert config["target_train_rows"] == train_rows
        assert config["target_validation_rows"] == val_rows
        assert config["target_total_rows"] == train_rows + val_rows
        signatures.add(config_signature(config))

    assert len(signatures) == len(CASES)

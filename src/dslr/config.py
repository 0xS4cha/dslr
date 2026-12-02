from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("config/default.yaml")


@dataclass
class PathConfig:
    dataset_path: str = "data/datasets/dataset_train.csv"
    test_dataset_path: str = "data/datasets/dataset_test.csv"
    model_path: str = "data/model.json"
    prediction_path: str = "data/houses.csv"


@dataclass
class TrainingConfig:
    learning_rate: float = 0.1
    iterations: int = 2000
    optimizer: str = "batch"
    hand_default: float = 0.5
    seed: int = 42


@dataclass
class Config:
    path: PathConfig = field(default_factory=PathConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


def _build_section[T](cls: type[T], name: str, raw: Any, source: Path) -> T:
    if raw is None:
        return cls()
    if not isinstance(raw, dict):
        raise ValueError(f"{source}: section '{name}' must be a mapping")
    allowed = {f.name for f in fields(cls)}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(
            f"{source}: unknown key(s) in '{name}': {', '.join(unknown)} "
            f"(allowed: {', '.join(sorted(allowed))})"
        )
    return cls(**raw)


def load_config(config_path: str | Path | None = None) -> Config:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        return Config()

    try:
        with open(path, "r", encoding="utf-8") as file:
            raw = yaml.safe_load(file) or {}
    except yaml.YAMLError as error:
        raise ValueError(f"{path}: invalid YAML: {error}") from error
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level must be a mapping")

    unknown = sorted(set(raw) - {"path", "training"})
    if unknown:
        raise ValueError(f"{path}: unknown section(s): {', '.join(unknown)}")

    return Config(
        path=_build_section(PathConfig, "path", raw.get("path"), path),
        training=_build_section(TrainingConfig, "training", raw.get("training"), path),
    )
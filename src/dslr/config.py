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


DEFAULT_FEATURES = [
    "Arithmancy",
    "Astronomy",
    "Herbology",
    "Defense Against the Dark Arts",
    "Divination",
    "Muggle Studies",
    "Ancient Runes",
    "History of Magic",
    "Transfiguration",
    "Potions",
    "Care of Magical Creatures",
    "Charms",
    "Flying"
]


@dataclass
class TrainingConfig:
    features: list[str] = field(default_factory=lambda: list(DEFAULT_FEATURES))
    learning_rate: float = 0.1
    iterations: int = 2000
    epochs: int = 20
    batch_size: int = 32
    val_split: float = 0.2
    optimizer: str = "batch"
    hand_default: float = 0.5
    seed: int = 42


@dataclass
class SweepConfig:
    learning_rate: str = "0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3"
    iterations: str = "5, 10, 25, 50, 100, 250, 500, 1000, 2000"
    epochs: str = "1, 2, 3, 5, 10, 20, 30, 50"
    batch_size: str = "1, 4, 8, 16, 32, 64, 128, 512"
    val_split: str = "0.05, 0.1, 0.2, 0.3, 0.4, 0.5"
    hand_default: str = "0, 0.25, 0.5, 0.75, 1"
    seed: str = "1, 2, 3, 4, 5, 6, 7, 8"
    optimizer: str = "batch, sgd, minibatch"


@dataclass
class GuiConfig:
    host: str = "127.0.0.1"
    port: int = 8050
    max_runs: int = 8
    curve_points: int = 250
    sweep_points: int = 150
    sweeps: SweepConfig = field(default_factory=SweepConfig)

    def __post_init__(self) -> None:
        """Turn a raw `sweeps` mapping from YAML into a SweepConfig."""
        if isinstance(self.sweeps, dict):
            try:
                self.sweeps = SweepConfig(**self.sweeps)
            except TypeError as error:
                raise ValueError(f"gui.sweeps: {error}") from None


@dataclass
class Config:
    path: PathConfig = field(default_factory=PathConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    gui: GuiConfig = field(default_factory=GuiConfig)


def _build_section[T](cls: type[T], name: str, raw: Any, source: Path) -> T:
    """Build a config dataclass from a YAML section, rejecting unknown keys."""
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
    """Load a YAML config file, falling back to defaults when it does not exist."""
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

    unknown = sorted(set(raw) - {"path", "training", "gui"})
    if unknown:
        raise ValueError(f"{path}: unknown section(s): {', '.join(unknown)}")

    return Config(
        path=_build_section(PathConfig, "path", raw.get("path"), path),
        training=_build_section(TrainingConfig, "training", raw.get("training"), path),
        gui=_build_section(GuiConfig, "gui", raw.get("gui"), path),
    )

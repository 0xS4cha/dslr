
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Any
import json
import math
import os

from polars import DataFrame


@dataclass
class TrainingMetadata:
    houses: list[str] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    dataset_path: str | None = None
    seed: int | None = None
    learning_rate: float | None = None
    epochs: int | None = None


@dataclass
class Model:
    weights: float = 0.0
    means: float = 0.0
    metadata: TrainingMetadata = field(
        default_factory=TrainingMetadata
    )

    def is_finite(self) -> bool:
        return (math.isfinite(self.weights) and math.isfinite(self.means))

    def save(self, path: str | Path) -> None:
        if not self.is_finite():
            raise ValueError("Cannot save model with non-finite parameters")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "weights": self.weights,
            "means": self.means,
            "metadata": asdict(self.metadata),
        }

        tmp = path.with_suffix(path.suffix + ".tmp")

        try:
            with tmp.open("w", encoding="utf-8") as file:
                json.dump(data, file, indent=4, allow_nan=False)
                file.write("\n")

            os.replace(tmp, path)

        finally:
            tmp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path) -> "Model":
        path = Path(path)

        if not path.exists():
            return cls()

        try:
            with path.open("r", encoding="utf-8") as file:
                data = json.load(file)

            metadata = TrainingMetadata(**data.get("metadata", {}))

            model = cls(
                weights=float(data["weights"]),
                means=float(data["means"]),
                metadata=metadata,
            )

        except (json.JSONDecodeError, KeyError, TypeError,
                ValueError, OSError) as error:
            raise ValueError(f"Invalid model file {path}: {error}") from error

        if not model.is_finite():
            raise ValueError(f"Invalid model file {path}: non-finite parameters")

        return model

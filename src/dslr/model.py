from pathlib import Path
from dataclasses import dataclass, field, asdict
import json
import math
import os

import numpy as np

from .preprocess_data import Preprocessor


@dataclass
class TrainingMetadata:
    houses: list[str] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    dataset_path: str | None = None
    seed: int | None = None
    learning_rate: float | None = None
    iterations: int | None = None
    epochs: int | None = None
    batch_size: int | None = None
    optimizer: str | None = None
    hand_default: float = 0.5
    val_split: float | None = None
    train_accuracy: float | None = None
    val_accuracy: float | None = None


@dataclass
class Model:
    weights: dict[str, list[float]] = field(default_factory=dict)
    means: dict[str, float] = field(default_factory=dict)
    stds: dict[str, float] = field(default_factory=dict)
    metadata: TrainingMetadata = field(
        default_factory=TrainingMetadata
    )

    def preprocessor(self) -> Preprocessor:
        """Preprocessor restored with the means and stds used in training."""
        prep = Preprocessor(self.metadata.columns, self.metadata.hand_default)
        prep.means, prep.stds = dict(self.means), dict(self.stds)
        return prep

    def predict(self, X: np.ndarray) -> list[str]:
        """Predict the house with the highest score for each row."""
        houses = self.metadata.houses
        X = np.column_stack([np.ones(len(X)), X])
        W = np.column_stack([self.weights[h] for h in houses])
        scores = X @ W
        return [houses[i] for i in scores.argmax(axis=1)]

    def is_finite(self) -> bool:
        """True if no parameter is NaN or infinite."""
        return (
            all(math.isfinite(value) for values in self.weights.values() for value in values)
            and all(math.isfinite(value) for value in self.means.values())
            and all(math.isfinite(value) for value in self.stds.values())
        )

    def save(self, path: str | Path) -> None:
        """Write the model to JSON atomically."""
        if not self.is_finite():
            raise ValueError("Cannot save model with non-finite parameters")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "weights": self.weights,
            "means": self.means,
            "stds": self.stds,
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
        """Read and validate a model from a JSON file."""
        path = Path(path)

        if not path.exists():
            raise ValueError(f"Model file not found: {path} (run training first)")

        try:
            with path.open("r", encoding="utf-8") as file:
                data = json.load(file)

            metadata_data = data.get("metadata", {})
            metadata = TrainingMetadata(**metadata_data)

            model = cls(
                weights={
                    house: [float(value) for value in values]
                    for house, values in data["weights"].items()
                },
                means={column: float(value) for column, value in data["means"].items()},
                stds={column: float(value) for column, value in data["stds"].items()},
                metadata=metadata,
            )

        except (json.JSONDecodeError, KeyError, TypeError, ValueError, OSError) as error:
            raise ValueError(f"Invalid model file {path}: {error}") from error

        if not model.is_finite():
            raise ValueError(f"Invalid model file {path}: non-finite parameters")

        return model

import argparse
import numpy as np
import polars as pl

from .utils import _pick
from .config import load_config
from .model import Model, TrainingMetadata
from .preprocess_data import Preprocessor, SCHEMA


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

def gradient_descent(model: Model, df: pl.DataFrame) -> dict[str, list[float]]:
    meta = model.metadata
    config = load_config(args.config)
    X = df.select(meta.columns).to_numpy()
    X = np.column_stack([np.ones(X.shape[0]), X])
    labels = df["Hogwarts House"].cast(pl.String).to_numpy()
    weights: dict[str, list[float]] = {}
    for house in meta.houses:
        y = (labels == house).astype(float)
        w = np.zeros(X.shape[1])
        for _ in range(meta.iterations):
            predictions = sigmoid(X @ w)
            w -= meta.learning_rate * (X.T @ (predictions - y)) / len(X)
        weights[house] = w.tolist()
    return weights

def stochastic_gradient_descent(
    model: Model,
    df: pl.DataFrame,
) -> dict[str, list[float]]:
    meta = model.metadata
    rng = np.random.default_rng(meta.seed)
    X = df.select(meta.columns).to_numpy()
    X = np.column_stack([np.ones(X.shape[0]), X])
    labels = df["Hogwarts House"].cast(pl.String).to_numpy()
    weights: dict[str, list[float]] = {}
    for house in meta.houses:
        y = (labels == house).astype(float)
        w = np.zeros(X.shape[1])
        for index in rng.integers(0, len(X), size=meta.iterations):
            prediction = sigmoid(X[index] @ w)
            w -= meta.learning_rate * (prediction - y[index]) * X[index]
        weights[house] = w.tolist()
    return weights


def fit(
    df: pl.DataFrame,
    houses: list[str],
    columns: list[str],
    means: dict[str, float],
    stds: dict[str, float],
    learning_rate: float,
    seed: int,
    iterations: int,
    optimizer: str = "batch",
    dataset_path: str | None = None,
    hand_default: float = 0.5,
) -> Model:
    metadata = TrainingMetadata(
        houses=houses,
        columns=columns,
        dataset_path=dataset_path,
        seed=seed,
        learning_rate=learning_rate,
        iterations=iterations,
        optimizer=optimizer,
        hand_default=hand_default,
    )
    model = Model(means=means, stds=stds, metadata=metadata)
    if optimizer == "batch":
        model.weights = gradient_descent(model, df)
    elif optimizer == "sgd":
        model.weights = stochastic_gradient_descent(model, df)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer}")
    return model

def run_train(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    model_path = _pick(args.dest, config.path.model_path)
    dataset_path = _pick(args.dataset, config.path.dataset_path)
    learning_rate = _pick(args.learning_rate, config.training.learning_rate)
    iterations = _pick(args.iterations, config.training.iterations)
    seed = _pick(args.seed, config.training.seed)
    hand_default = _pick(args.hand_default, config.training.hand_default)
    optimizer = _pick(args.optimizer, config.training.optimizer)
    if optimizer not in {"batch", "sgd"}:
        raise ValueError(f"Unknown optimizer: {optimizer}")

    prep = Preprocessor()
    train_df = prep.load_data(SCHEMA, dataset_path).drop_nulls("Hogwarts House")
    train_scaled = prep.fit_transform(train_df, hand_default, True)
    houses = prep.get_houses(train_df)
    columns = prep.get_feature_columns(train_scaled)

    model = fit(
        train_scaled,
        houses,
        columns,
        prep.means,
        prep.stds,
        learning_rate,
        seed,
        iterations,
        optimizer,
        str(dataset_path),
        hand_default,
    )
    model.save(model_path)
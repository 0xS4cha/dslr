import argparse
import logging
from collections.abc import Callable

import numpy as np
import polars as pl

from . import stats
from .utils import _pick
from .config import load_config
from .model import Model, TrainingMetadata
from .preprocess_data import HOUSE_COL, Preprocessor, SCHEMA

logger = logging.getLogger(__name__)

OPTIMIZERS = ("batch", "sgd", "minibatch")

Trace = Callable[[np.ndarray, int], None]
"""Called after every weight update with (weights, number of samples used)."""

Optimizer = Callable[..., np.ndarray]


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Logistic function, clipped to avoid overflow."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def cost(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """Log-loss of the weights `w` on (X, y)."""
    h = np.clip(sigmoid(X @ w), 1e-15, 1 - 1e-15)
    return float(-(y @ np.log(h) + (1 - y) @ np.log(1 - h)) / len(y))


def gradient(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Gradient of the log-loss with respect to `w`."""
    return X.T @ (sigmoid(X @ w) - y) / len(y)


def batch_gd(learning_rate: float, iterations: int) -> Optimizer:
    """Optimizer doing full-batch gradient descent."""
    def run(X, y, w, rng, trace: Trace | None = None):
        """Run `iterations` full-batch steps on (X, y) from `w`."""
        for _ in range(iterations):
            w -= learning_rate * gradient(X, y, w)
            if trace is not None:
                trace(w, len(X))
        return w
    return run


def minibatch_gd(learning_rate: float, epochs: int, batch_size: int) -> Optimizer:
    """Optimizer doing shuffled mini-batch gradient descent."""
    def run(X, y, w, rng, trace: Trace | None = None):
        """Run `epochs` shuffled passes of mini-batch steps on (X, y) from `w`."""
        for _ in range(epochs):
            order = rng.permutation(len(X))
            for start in range(0, len(X), batch_size):
                idx = order[start : start + batch_size]
                w -= learning_rate * gradient(X[idx], y[idx], w)
                if trace is not None:
                    trace(w, len(idx))
        return w
    return run


def sgd(learning_rate: float, epochs: int) -> Optimizer:
    """Stochastic gradient descent: mini-batches of one sample."""
    return minibatch_gd(learning_rate, epochs, batch_size=1)


def make_optimizer(meta: TrainingMetadata) -> Optimizer:
    """Build the optimizer described by the metadata."""
    if meta.optimizer == "batch":
        return batch_gd(meta.learning_rate, meta.iterations)
    if meta.optimizer == "sgd":
        return sgd(meta.learning_rate, meta.epochs)
    if meta.optimizer == "minibatch":
        return minibatch_gd(meta.learning_rate, meta.epochs, meta.batch_size)
    raise ValueError(f"Unknown optimizer: {meta.optimizer} (allowed: {', '.join(OPTIMIZERS)})")


def with_bias(X: np.ndarray) -> np.ndarray:
    """Prepend a column of ones for the bias term."""
    return np.column_stack([np.ones(len(X)), X])


def stratified_split(
    df: pl.DataFrame, val_ratio: float, seed: int | None
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split into train / validation, keeping the house proportions."""
    if not 0 < val_ratio < 1:
        raise ValueError(f"val_split must be in ]0, 1[, got {val_ratio}")
    rng = np.random.default_rng(seed)
    labels = df[HOUSE_COL].cast(pl.String).to_numpy()
    val_idx: list[int] = []
    for house in sorted(set(labels)):
        rows = np.flatnonzero(labels == house)
        rng.shuffle(rows)
        val_idx.extend(rows[: round(len(rows) * val_ratio)].tolist())
    is_val = np.zeros(len(df), dtype=bool)
    is_val[val_idx] = True
    return df.filter(~pl.Series(is_val)), df.filter(pl.Series(is_val))


def fit(df: pl.DataFrame, meta: TrainingMetadata) -> tuple[Model, dict[str, float]]:
    """Train one one-vs-rest classifier per house; return the model and final costs."""
    prep = Preprocessor(meta.columns, meta.hand_default).fit(df)
    X = with_bias(prep.transform(df, True).to_numpy())
    labels = df[HOUSE_COL].cast(pl.String).to_numpy()
    rng = np.random.default_rng(meta.seed)
    optimize = make_optimizer(meta)

    weights: dict[str, list[float]] = {}
    costs: dict[str, float] = {}
    for house in meta.houses:
        y = (labels == house).astype(float)
        w = optimize(X, y, np.zeros(X.shape[1]), rng)
        weights[house] = w.tolist()
        costs[house] = cost(X, y, w)

    model = Model(weights=weights, means=prep.means, stds=prep.stds, metadata=meta)
    return model, costs


def evaluate(model: Model, df: pl.DataFrame) -> float:
    """Accuracy of the model on a labelled frame."""
    X = model.preprocessor().transform(df, True).to_numpy()
    return stats.accuracy(df[HOUSE_COL].cast(pl.String).to_list(), model.predict(X))


def run_train(args: argparse.Namespace, inCommand: bool = True) -> None:
    """CLI `train`: train the model (with an optional hold-out score) and save it."""
    config = load_config(args.config)
    t = config.training
    model_path = _pick(args.dest, config.path.model_path)
    dataset_path = _pick(args.dataset, config.path.dataset_path)
    optimizer = _pick(args.optimizer, t.optimizer)
    if optimizer not in OPTIMIZERS:
        raise ValueError(f"Unknown optimizer: {optimizer} (allowed: {', '.join(OPTIMIZERS)})")
    val_split = _pick(args.val_split, t.val_split)

    df = Preprocessor.load_data(SCHEMA, dataset_path).drop_nulls(HOUSE_COL)
    meta = TrainingMetadata(
        houses=Preprocessor.get_houses(df),
        columns=list(t.features),
        dataset_path=str(dataset_path),
        seed=_pick(args.seed, t.seed),
        learning_rate=_pick(args.learning_rate, t.learning_rate),
        iterations=_pick(args.iterations, t.iterations),
        epochs=_pick(args.epochs, t.epochs),
        batch_size=_pick(args.batch_size, t.batch_size),
        optimizer=optimizer,
        hand_default=_pick(args.hand_default, t.hand_default),
    )
    logger.info(f"features ({len(meta.columns)}): {', '.join(meta.columns)}")
    logger.info(f"optimizer: {optimizer}")

    if val_split > 0:
        train_df, val_df = stratified_split(df, val_split, meta.seed)
        held_out, _ = fit(train_df, meta)
        meta.val_split = val_split
        meta.train_accuracy = evaluate(held_out, train_df)
        meta.val_accuracy = evaluate(held_out, val_df)
        logger.info(
            f"hold-out: {len(train_df)} train / {len(val_df)} validation rows "
            f"(validation never seen by preprocessing nor training)"
        )
        logger.info(f"train accuracy:      {meta.train_accuracy:.4f}")
        logger.info(f"validation accuracy: {meta.val_accuracy:.4f}")

    model, costs = fit(df, meta)
    for house, j in costs.items():
        logger.info(f"final cost {house:<11} {j:.5f}")
    if inCommand:
        model.save(model_path)
        logger.info(f"model saved to {model_path}")
    else:
        return model
        
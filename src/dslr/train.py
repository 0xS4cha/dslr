import argparse
import numpy as np
import polars as pl

from .utils import _pick
from .config import load_config
from .model import Model, TrainingMetadata
from .preprocess_data import Preprocessor

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def stochastic_gradient_descent(model, df):
    rng = np.random.default_rng(model.metadata.seed)
    X = df[model.metadata.columns]

    mean = X.mean()
    X = X.fill_nan(mean)
    std = X.std()
    X = ((X - mean) / std).to_numpy()
    X = np.hstack([np.ones((len(X), 1)), X])
    weights = {}
    for house in HOUSES:
        y = (df["Hogwarts House"] == house).astype(float).to_numpy()
        w = np.zeros(X.shape[1])
        for _ in range(epochs):
            for i in rng.permutation(len(X)):
                pred = sigmoid(X[i] @ w)
                w -= lr * (pred - y[i]) * X[i]
        weights[house] = w
    return weights, mean, std

def fit(df: DataFrame, houses: list, columns: list) -> Model:
    metadata = TrainingMetadata(
        houses=houses,
        columns=columns,
        seed=42,
        learning_rate=0.01,
        epochs=1000,
    )

    model = Model(metadata=metadata)
    weights, means = stochastic_gradient_descent(model, df)

    model.weights = weights
    model.means = means

    return model



def run_train(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    model_path = _pick(args.dest, config.path.model_path)
    dataset_path = _pick(args.dest, config.path.dataset_path)

    prep = Preprocessor()
    train_df = prep.load_data(dataset_path)
    train_scaled = prep.fit_transform(train_df)
    houses = prep.get_houses(train_df)
    columns = prep.get_columns(train_df)

    model = fit(train_scaled, houses, columns)
    model.save(model_path)
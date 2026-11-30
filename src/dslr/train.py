import argparse
import numpy as np
import polars as pl

from .utils import _pick
from .config import load_config
from .model import Model, TrainingMetadata

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def stochastic_gradient_descent(model, df):
    rng = np.random.default_rng(model.metadata.seed)
    X = df[model.metadata.columns]

    mean = X.mean()
    X = X.fill_nan(mean)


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

    df = pl.read_csv(
        config.path.dataset_path,
        schema_overrides={
            "Index": pl.UInt32,
            "Hogwarts House": pl.Categorical,
            "First Name": pl.Categorical,
            "Last Name": pl.Categorical,
            "Birthday": pl.Date,
            "Best Hand": pl.Categorical,
            "Arithmancy": pl.Float32,
            "Herbology": pl.Float32,
            "Defense Against the Dark Arts": pl.Float32,
            "Divination": pl.Float32,
            "Muggle Studies": pl.Float32,
            "Ancient Runes": pl.Float32,
            "History of Magic": pl.Float32,
            "Transfiguration": pl.Float32,
            "Potions": pl.Float32,
            "Care of Magical Creatures": pl.Float32,
            "Charms": pl.Float32,
            "Flying": pl.Float32,
        },
        try_parse_dates=True,
    )

    model = fit(df, [], [])
    model.save(model_path)
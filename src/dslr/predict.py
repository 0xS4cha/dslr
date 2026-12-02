import argparse
from pathlib import Path

import polars as pl

from .utils import _pick
from .config import load_config
from .model import Model
from .preprocess_data import Preprocessor, SCHEMA


def run_predict(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    model_path = Path(_pick(args.model, config.path.model_path))
    dataset_path = Path(_pick(args.dataset, config.path.test_dataset_path))
    prediction_path = Path(_pick(args.dest, config.path.prediction_path))

    model = Model.load(model_path)

    prep = Preprocessor(feature_cols=list(model.means))
    prep.means, prep.stds = model.means, model.stds
    df = prep.load_data(SCHEMA, dataset_path)
    scaled = prep.transform(df, model.metadata.hand_default)

    X = scaled.select(model.metadata.columns).to_numpy()
    out = pl.DataFrame({"Index": df["Index"], "Hogwarts House": model.predict(X)})

    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    out.write_csv(prediction_path)
    print(f"{len(out)} predictions written to {prediction_path}")

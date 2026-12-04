import argparse
import logging
from pathlib import Path

import polars as pl

from .utils import pick
from .config import load_config
from .model import Model
from .preprocess_data import Preprocessor, SCHEMA

logger = logging.getLogger(__name__)

def run_predict(args: argparse.Namespace) -> None:
    """CLI `predict`: write the predicted house of each student to a CSV."""
    config = load_config(args.config)
    model_path = Path(pick(args.model, config.path.model_path))
    dataset_path = Path(pick(args.dataset, config.path.test_dataset_path))
    prediction_path = Path(pick(args.dest, config.path.prediction_path))

    model = Model.load(model_path)

    df = Preprocessor.load_data(SCHEMA, dataset_path)
    X = model.preprocessor().transform(df, False).to_numpy()
    out = pl.DataFrame({"Index": df["Index"], "Hogwarts House": model.predict(X)})

    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    out.write_csv(prediction_path)
    logger.info(f"{len(out)} predictions written to {prediction_path}")

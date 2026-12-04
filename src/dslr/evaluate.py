import argparse
import logging
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.multiclass import OneVsRestClassifier
from rich.console import Console
from rich.table import Table
from dataclasses import dataclass, field

from . import stats
from .config import load_config
from .model import Model, TrainingMetadata
from .preprocess_data import HOUSE_COL, SCHEMA, Preprocessor
from .train import fit, stratified_split
from .utils import pick

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class TableStyle:
    label_width: int = 7
    cell_width: int = 15
    cell_padding: int = 3

def make_reference(meta: TrainingMetadata):
    """Build the scikit-learn model equivalent to our training settings."""
    if meta.optimizer == "batch":
        return OneVsRestClassifier(LogisticRegression(C=np.inf, max_iter=10_000))
    return SGDClassifier(
        loss="log_loss",
        penalty=None,
        learning_rate="constant",
        eta0=meta.learning_rate,
        max_iter=meta.epochs,
        tol=None,
        random_state=meta.seed,
    )


def labels(df: pl.DataFrame) -> list[str]:
    """House labels of a frame as a list of strings."""
    return df[HOUSE_COL].cast(pl.String).to_list()


def run_evaluate(args: argparse.Namespace) -> None:
    """CLI `evaluate`: compare our model's accuracy with scikit-learn's."""
    config = load_config(args.config)
    meta = Model.load(Path(pick(args.model, config.path.model_path))).metadata
    dataset_path = pick(args.dataset, meta.dataset_path)
    val_split = meta.val_split or 0.2

    console = Console()
    table_diff = Table()
    table_comp = Table()
    style = TableStyle()

    df = Preprocessor.load_data(SCHEMA, dataset_path).drop_nulls(HOUSE_COL)
    train_df, val_df = stratified_split(df, val_split, meta.seed)

    ours, _ = fit(train_df, meta)
    prep = ours.preprocessor()
    X_train = prep.transform(train_df, True).to_numpy()
    X_val = prep.transform(val_df, True).to_numpy()
    y_train, y_val = labels(train_df), labels(val_df)

    reference = make_reference(meta).fit(X_train, y_train)

    logger.info(f"dataset: {dataset_path}")
    logger.info(f"split: {len(train_df)} train / {len(val_df)} validation (seed {meta.seed})")
    logger.info(f"optimizer: {meta.optimizer} vs {type(reference).__name__}")
    if meta.optimizer == "minibatch":
        logger.info("note: sklearn has no minibatch logistic regression, compared to plain SGD")
    print()

    table_comp.add_column("", style="bold magenta", width=style.label_width, no_wrap=True)
    table_comp.add_column("train", justify="right", width=style.cell_width)
    table_comp.add_column("val", justify="right", width=style.cell_width)

    for name, predict in (("dslr", ours.predict), ("sklearn", reference.predict)):
        train_acc = stats.accuracy(y_train, list(predict(X_train)))
        val_acc = stats.accuracy(y_val, list(predict(X_val)))
        table_comp.add_row(name, f"{train_acc:>8.4f}", f"{val_acc:>8.4f}")

    console.print(table_comp)

    ours_val, ref_val = ours.predict(X_val), list(reference.predict(X_val))
    print()
    disagreements = [
        (truth, a, b) for truth, a, b in zip(y_val, ours_val, ref_val) if a != b
    ]

    table_diff.add_column("true", justify="center", style="green", width=style.cell_width, no_wrap=True)
    table_diff.add_column("sslr", justify="center", width=style.cell_width, no_wrap=True)
    table_diff.add_column("sklearn", justify="center", width=style.cell_width, no_wrap=True)

    for task in disagreements:
        table_diff.add_row(str(task[0]), task[1], task[2])

    console.print(table_diff)
    print()
    logger.info(f"agreement on validation: {stats.accuracy(ours_val, ref_val):.4f}")
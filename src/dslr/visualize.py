import argparse
import polars as pl
import plotly.express as px
import numpy as np
from itertools import combinations

from .utils import _pick
from .config import load_config
from .preprocess_data import Preprocessor, SCHEMA, HOUSE_COL, HAND_COL


def run_histogram(args: argparse.Namespace) -> None:
    scaled = _get_scaled_df(args, False)

    long = scaled.drop(HAND_COL).unpivot(index=HOUSE_COL, variable_name="Course", value_name="Score")

    fig = px.histogram(
        long,
        x="Score",
        color=HOUSE_COL,
        facet_col="Course",
        facet_col_wrap=4,
        barmode="overlay",
        opacity=0.5,
        histnorm="percent",
    )
    fig.update_xaxes(matches=None, showticklabels=True)
    fig.show()


def run_scatter_plot(args: argparse.Namespace) -> None:
    scaled = _get_scaled_df(args, True)

    courses = scaled.drop(HAND_COL).drop(HOUSE_COL)

    corr_matrix = courses.corr().to_numpy()
    labels = courses.columns

    best_pair, best_value = None, 0
    for i, j in combinations(range(len(labels)), 2):
        value = corr_matrix[i, j]
        if abs(value) > abs(best_value):
            best_pair = (labels[i], labels[j])
            best_value = value

    fig = px.scatter(
        scaled,
        x=best_pair[0],
        y=best_pair[1],
    )
    fig.show()


def run_pair_plot(args: argparse.Namespace) -> None:
    raise NotImplementedError("pair_plot is not implemented yet")

def _get_scaled_df(args: argparse.Namespace, impute: bool) -> pl.DataFrame:
    config = load_config(args.config)
    hand_default = _pick(args.hand_default, config.training.hand_default)

    prep = Preprocessor()
    df = prep.load_data(SCHEMA, args.dataset)
    scaled = prep.fit_transform(df, hand_default, impute)

    return scaled
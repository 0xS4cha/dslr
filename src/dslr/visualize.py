import argparse
import polars as pl
import plotly.express as px
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from itertools import combinations
from scipy.stats import ks_2samp


from .utils import _pick
from .config import load_config
from .preprocess_data import Preprocessor, SCHEMA, HOUSE_COL, HAND_COL


def run_histogram(args: argparse.Namespace) -> None:
    """CLI `histogram`: show the course most homogeneous across houses."""
    scaled = _get_scaled_df(args, False)
    courses = scaled.drop(HAND_COL).drop(HOUSE_COL)
    long = scaled.drop(HAND_COL).unpivot(index=HOUSE_COL, variable_name="Course", value_name="Score")
    houses = long[HOUSE_COL].drop_nulls().unique().to_list()

    full_res = {}
    for col in courses.columns:
        col_res = []
        for h1, h2 in combinations(houses, 2):
            course = long.filter(pl.col("Course") == col).drop_nulls("Score")
            a = course.filter(pl.col(HOUSE_COL) == h1)["Score"].to_numpy()
            b = course.filter(pl.col(HOUSE_COL) == h2)["Score"].to_numpy()
            ks = ks_2samp(a, b)
            col_res.append(ks.statistic)
        full_res[col] = max(col_res)

    best_course = min(full_res, key=full_res.get)


    fig = px.histogram(
        long.filter(pl.col("Course") == best_course),
        x="Score",
        color=HOUSE_COL, 
        barmode="overlay",
        opacity=0.5,
        histnorm="percent",
        title=f"The course that has the most homogeneous score distribution across the four houses is {best_course}.",
    )
    fig.show()


def run_scatter_plot(args: argparse.Namespace) -> None:
    """CLI `scatter_plot`: show the two most correlated courses."""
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
        title=f"The pair of courses that are the most similar is {best_pair[0]} / {best_pair[1]}.",
    )
    fig.show()


def run_pair_plot(args: argparse.Namespace) -> None:
    """CLI `pair_plot`: show the scatter matrix of all courses."""
    scaled = _get_scaled_df(args, False)
    
    wide = scaled.drop(HAND_COL)
    features = [c for c in wide.columns if c != HOUSE_COL]

    # grid = sns.pairplot(wide.to_pandas(), hue=HOUSE_COL, corner=True, plot_kws={"s": 8})
    # plt.show()

    fig = px.scatter_matrix(
        wide,
        dimensions=features,
        color=HOUSE_COL,
        opacity=0.5,
    )
    fig.update_traces(diagonal_visible=False, showupperhalf=False, marker_size=3)
    fig.show()


def _get_scaled_df(args: argparse.Namespace, impute: bool) -> pl.DataFrame:
    """Load the dataset given on the CLI and standardise it."""
    config = load_config(args.config)
    hand_default = _pick(args.hand_default, config.training.hand_default)

    prep = Preprocessor()
    df = prep.load_data(SCHEMA, args.dataset)
    scaled = prep.fit_transform(df, impute)

    return scaled

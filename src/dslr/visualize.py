import argparse
import polars as pl
import plotly.express as px

from .utils import _pick
from .config import load_config
from .preprocess_data import Preprocessor, SCHEMA, HOUSE_COL, HAND_COL


def run_histogram(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    hand_default = _pick(args.hand_default, config.training.hand_default)

    prep = Preprocessor()
    df = prep.load_data(SCHEMA, args.dataset)
    scaled = prep.fit_transform(df, hand_default, False)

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
    config = load_config(args.config)
    hand_default = _pick(args.hand_default, config.training.hand_default)

    prep = Preprocessor()
    df = prep.load_data(SCHEMA, args.dataset)
    scaled = prep.fit_transform(df, hand_default, True)

    courses = scaled.drop(HAND_COL).drop(HOUSE_COL)
    corr = courses.corr()

    fig = px.imshow(
        corr.to_numpy(),
        x=courses.columns,
        y=courses.columns,
        zmin=-1, zmax=1,
        color_continuous_scale="RdBu_r",
    )
    fig.show()


def run_pair_plot(args: argparse.Namespace) -> None:
    raise NotImplementedError("pair_plot is not implemented yet")

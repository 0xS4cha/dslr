import argparse
from collections.abc import Callable
from dataclasses import dataclass, field

import polars as pl
from rich import box
from rich.console import Console
from rich.table import Table

from . import stats
from .preprocess_data import SCHEMA, Preprocessor

Stat = Callable[[list[float | None]], float]


def _default_stats() -> dict[str, Stat]:
    """Return the statistics shown by `describe`, in display order."""
    return {
        "Count": stats.count,
        "Mean": stats.mean,
        "Std": stats.std,
        "Min": stats.minimum,
        "25%": lambda v: stats.percentile(v, 25),
        "50%": lambda v: stats.percentile(v, 50),
        "75%": lambda v: stats.percentile(v, 75),
        "Max": stats.maximum,
        "Missing": stats.missing,
        "Var": stats.variance,
        "Range": stats.value_range,
        "IQR": stats.iqr,
        "Skew": stats.skewness,
    }


@dataclass(frozen=True)
class DescribeConfig:
    stats: dict[str, Stat] = field(default_factory=_default_stats)
    ignored_columns: frozenset[str] = frozenset({"Index"})


@dataclass(frozen=True)
class TableStyle:
    label_width: int = 7
    cell_width: int = 15
    cell_padding: int = 3
    precision: int = 6


@dataclass
class Summary:
    stat_names: list[str]
    values: dict[str, dict[str, float | None]]

    @property
    def features(self) -> list[str]:
        """Names of the described features."""
        return list(self.values)


def numerical_features(df: pl.DataFrame, config: DescribeConfig) -> list[str]:
    """Numerical columns of the frame, minus the ignored ones."""
    return [
        name
        for name, dtype in df.schema.items()
        if dtype.is_numeric() and name not in config.ignored_columns
    ]


def compute(values: list[float | None], stat: Stat) -> float | None:
    """Apply a statistic to a column, returning None when it is undefined."""
    try:
        return float(stat(values))
    except ValueError:
        return None


def describe_frame(df: pl.DataFrame, config: DescribeConfig) -> Summary:
    """Compute every statistic for every numerical feature."""
    values = {}
    for feature in numerical_features(df, config):
        column = df[feature].to_list()
        values[feature] = {name: compute(column, stat) for name, stat in config.stats.items()}
    return Summary(stat_names=list(config.stats), values=values)


def build_table(summary: Summary, features: list[str], style: TableStyle) -> Table:
    """Build a rich table for a subset of the features."""
    table = Table(box=box.SIMPLE_HEAVY, header_style="bold cyan", pad_edge=False)
    table.add_column("", style="bold magenta", width=style.label_width, no_wrap=True)
    for feature in features:
        table.add_column(feature, justify="right", width=style.cell_width)
    for name in summary.stat_names:
        cells = [
            "NaN" if (v := summary.values[f][name]) is None else f"{v:.{style.precision}f}"
            for f in features
        ]
        table.add_row(name, *cells)
    return table


def render(summary: Summary, style: TableStyle, console: Console) -> None:
    """Print the summary, split in as many tables as needed to fit the terminal."""
    features = summary.features
    if not features:
        console.print("[yellow]No numerical feature found.[/]")
        return
    per_table = max(1, (console.width - style.label_width) // (style.cell_width + style.cell_padding))
    for start in range(0, len(features), per_table):
        console.print(build_table(summary, features[start : start + per_table], style))


def run_describe(args: argparse.Namespace) -> None:
    """CLI `describe`: print statistics for every numerical feature."""
    df = Preprocessor().load_data(SCHEMA, args.dataset)
    render(describe_frame(df, DescribeConfig()), TableStyle(), Console())

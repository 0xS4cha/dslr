import polars as pl
from pathlib import Path

from . import stats
from .dataset import Dataset


SCHEMA = {
    "Index": pl.UInt32,
    "Hogwarts House": pl.Categorical,
    "First Name": pl.String,
    "Last Name": pl.String,
    "Birthday": pl.Date,
    "Best Hand": pl.Categorical,
    "Arithmancy": pl.Float64,
    "Astronomy": pl.Float64,
    "Herbology": pl.Float64,
    "Defense Against the Dark Arts": pl.Float64,
    "Divination": pl.Float64,
    "Muggle Studies": pl.Float64,
    "Ancient Runes": pl.Float64,
    "History of Magic": pl.Float64,
    "Transfiguration": pl.Float64,
    "Potions": pl.Float64,
    "Care of Magical Creatures": pl.Float64,
    "Charms": pl.Float64,
    "Flying": pl.Float64
}

HAND_COL = "Best Hand"
HOUSE_COL = "Hogwarts House"
HAND_ENCODING = {"Left": 0.0, "Right": 1.0}


class Preprocessor(Dataset):
    def __init__(
        self,
        schema: dict[str, pl.DataType] = SCHEMA,
        feature_cols: list[str] = [
            k for k, v in SCHEMA.items()
            if v == pl.Float64
        ],
    ) -> None:
        self.schema = schema
        self.feature_cols = feature_cols
        self.means: dict[str, float] = {}
        self.stds: dict[str, float] = {}

    def fit(self, df: pl.DataFrame) -> "Preprocessor":
        for c in self.feature_cols:
            values = df[c].to_list()
            if stats.count(values) == 0:
                raise ValueError(f"column '{c}' has no valid value to fit on")
            self.means[c] = stats.mean(values)
            self.stds[c] = stats.std(values) or 1.0
        return self

    def transform(self, df: pl.DataFrame, hand_default: float, impute: bool) -> pl.DataFrame:
        if not self.means:
            raise RuntimeError(
                "Preprocessor must be fitted before calling transform()."
            )

        scaled = [
            ((self._scale_column(c, impute) - self.means[c]) / self.stds[c])
            .cast(pl.Float64)
            .alias(c)
            for c in self.feature_cols
        ]
        hand = (
            pl.col(HAND_COL)
            .cast(pl.String)
            .replace_strict(HAND_ENCODING, default=hand_default, return_dtype=pl.Float64)
            .alias(HAND_COL)
        )
        keep = [pl.col(HOUSE_COL)] if HOUSE_COL in df.columns else []
        return df.select(keep + scaled + [hand])

    def _scale_column(self, c: str, impute: bool) -> pl.Expr:
        if impute:
            return pl.col(c).fill_null(self.means[c])
        return pl.col(c)

    def fit_transform(self, df: pl.DataFrame, hand_default: float, impute: bool) -> pl.DataFrame:
        return self.fit(df).transform(df, hand_default, impute)

    def get_houses(self, df: pl.DataFrame) -> list[str]:
        return sorted(df[HOUSE_COL].cast(pl.String).drop_nulls().unique().to_list())

    def get_columns(self, df: pl.DataFrame) -> list[str]:
        return df.columns

    def get_feature_columns(self, df: pl.DataFrame) -> list[str]:
        return [c for c in df.columns if c != HOUSE_COL]
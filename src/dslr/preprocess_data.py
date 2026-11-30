import polars as pl
from pathlib import Path

SCHEMA = {
    "Index": pl.UInt32,
    "Hogwarts House": pl.Utf8,
    "Birthday": pl.Date,
    "Herbology": pl.Float64,
    "Defense Against the Dark Arts": pl.Float64,
    "Divination": pl.Float64,
    "Muggle Studies": pl.Float64,
    "Ancient Runes": pl.Float64,
    "History of Magic": pl.Float64,
    "Transfiguration": pl.Float64,
    "Charms": pl.Float64,
    "Flying": pl.Float64,
}

FEATURE_COLS = [
    "Herbology",
    "Defense Against the Dark Arts",
    "Divination",
    "Muggle Studies",
    "Ancient Runes",
    "History of Magic",
    "Transfiguration",
    "Charms",
    "Flying",
]


class Preprocessor:
    def __init__(self, schema=SCHEMA, feature_cols=FEATURE_COLS) -> None:
        self.schema = schema
        self.feature_cols = list(feature_cols)
        self.means: dict[str, float] = {}
        self.stds: dict[str, float] = {}

    def load_data(self, path: Path) -> pl.DataFrame:
        return pl.read_csv(path, schema_overrides=self.schema)

    def fit(self, df: pl.DataFrame) -> "Preprocessor":
        self.means = {c: df[c].mean() for c in self.feature_cols}
        self.stds = {c: df[c].std() for c in self.feature_cols}
        return self

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        if not self.means:
            raise RuntimeError("preprocessor must be fitted before calling transform().")
        return df.with_columns([
            ((pl.col(c).fill_null(self.means[c]) - self.means[c]) / self.stds[c]).alias(c)
            for c in self.feature_cols
        ])

    def fit_transform(self, df: pl.DataFrame) -> pl.DataFrame:
        return self.fit(df).transform(df)

    def get_houses(self, df: pl.DataFrame) -> list[str]:
        return sorted(df["Hogwarts House"].drop_nulls().unique().to_list())

    def get_columns(self, df: pl.DataFrame) -> list[str]:
        return self.feature_cols
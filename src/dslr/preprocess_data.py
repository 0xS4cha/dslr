import polars as pl
from pathlib import Path

from .config import load_config

SCHEMA = {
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
    "Flying": pl.Float32
}

FEATURE_COLS = [
    "Arithmancy",
    "Herbology",
    "Defense Against the Dark Arts",
    "Divination",
    "Muggle Studies",
    "Ancient Runes",
    "History of Magic",
    "Transfiguration",
    "Potions",
    "Care of Magical Creatures",
    "Charms",
    "Flying"
]

class Preprocessor:
    def __init__(
        self,
        schema: dict[str, pl.DataType] = SCHEMA,
        feature_cols: list[str] = FEATURE_COLS,
    ) -> None:
        self.schema = schema
        self.feature_cols = feature_cols
        self.stats: dict[str, float] = {}

    def load_data(self, path: Path) -> pl.Dataframe:
        return pl.read_csv(
            path,
            schema_overrides=self.schema,
            try_parse_dates=True
        )

    def fit(self, df: pl.Dataframe) -> "Preprocessor":
        self.stats: pl.Dataframe = df.select([
            pl.col(c).mean().alias(f"{c}_mean") for c in FEATURE_COLS
            ] + [
            pl.col(c).std().alias(f"{c}_std") for c in FEATURE_COLS
        ]).row(0, named=True)
        return self
    
    def transform(self, df: pl.Dataframe) -> pl.Dataframe:
        if not self.stats:
            raise RuntimeError("preprocessor must be fitted before calling transform().")


        return df.with_columns([
            (
                (pl.col(c).fill_null(self.stats[f"{c}_mean"]) - self.stats[f"{c}_mean"])
                / self.stats[f"{c}_std"]
            ).cast(pl.Float32)
            for c in self.feature_cols
        ])

    def fit_transform(self, df: pl.Dataframe) -> pl.Dataframe:
        return self.fit(df).transform(df)

    def get_houses(self, df: pl.DataFrame) -> list[str]:
        return df["Hogwarts House"]
            .unique()
            .to_list()
    
    def get_columns(self, df: pl.DataFrame) -> list[str]:
        return df.columns()
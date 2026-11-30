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

config = load_config()
df = pl.read_csv(
    config.path.dataset_path,
    schema_overrides=SCHEMA,
    try_parse_dates=True
)

stats = df.select([
        pl.col(c).mean().alias(f"{c}_mean") for c in FEATURE_COLS
    ] + [
        pl.col(c).std().alias(f"{c}_std") for c in FEATURE_COLS
]).row(0, named=True)

df_scaled = df.with_columns([
    ((pl.col(c) - stats[f"{c}_mean"]) / stats[f"{c}_std"]).cast(pl.Float32)
    for c in FEATURE_COLS
])


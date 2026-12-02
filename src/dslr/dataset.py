from pathlib import Path

import polars as pl

class Dataset:
    @staticmethod
    def load_data(schema, path: Path) -> pl.DataFrame:
        return pl.read_csv(
            path,
            schema_overrides=schema,
            try_parse_dates=True,
        )

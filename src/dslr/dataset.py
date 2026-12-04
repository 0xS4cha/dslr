from pathlib import Path

import polars as pl

class Dataset:
    @staticmethod
    def load_data(schema, path: Path) -> pl.DataFrame:
        """Read a CSV file into a polars DataFrame with the given schema."""
        return pl.read_csv(
            path,
            schema_overrides=schema,
            try_parse_dates=True,
        )

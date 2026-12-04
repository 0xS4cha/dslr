import polars as pl

from . import stats
from .dataset import Dataset
from .config import DEFAULT_FEATURES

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

INDEX_COL = "Index"
HAND_COL = "Best Hand"
HOUSE_COL = "Hogwarts House"
HAND_ENCODING = {"Left": 0.0, "Right": 1.0}

COURSE_COLS = [k for k, v in SCHEMA.items() if v == pl.Float64]
SELECTABLE_FEATURES = COURSE_COLS + [HAND_COL]


def validate_features(features: list[str]) -> list[str]:
    """Check the feature list is non-empty, unique and selectable."""
    if not features:
        raise ValueError("at least one feature must be selected")
    if len(set(features)) != len(features):
        raise ValueError(f"duplicate feature in {features}")
    for f in features:
        if f in (HOUSE_COL, INDEX_COL):
            raise ValueError(f"'{f}' cannot be used as a feature (label / identifier)")
        if f not in SELECTABLE_FEATURES:
            raise ValueError(
                f"unknown feature '{f}' (allowed: {', '.join(SELECTABLE_FEATURES)})"
            )
    return list(features)


class Preprocessor(Dataset):
    def __init__(self, features: list[str] = DEFAULT_FEATURES + [HAND_COL, HOUSE_COL, True], hand_default: float = 0.5) -> None:
        """Keep the features to use and the value of a missing Best Hand."""
        self.features = features[0:len(features) - 1] if isinstance(features[len(features) - 1], bool) else validate_features(features)
        self.hand_default = hand_default
        self.means: dict[str, float] = {}
        self.stds: dict[str, float] = {}

    @property
    def numeric_features(self) -> list[str]:
        """Selected features that need standardisation."""
        return [f for f in self.features if f != HAND_COL]

    def fit(self, df: pl.DataFrame) -> "Preprocessor":
        """Learn the mean and std of each numeric feature."""
        self.means, self.stds = {}, {}
        for c in self.numeric_features:
            if c == HOUSE_COL:
                continue
            values = df[c].to_list()
            if stats.count(values) == 0:
                raise ValueError(f"column '{c}' has no valid value to fit on")
            self.means[c] = stats.mean(values)
            self.stds[c] = stats.std(values) or 1.0
        return self

    def transform(self, df: pl.DataFrame, impute: bool) -> pl.DataFrame:
        """Standardise the features and encode Best Hand."""
        if self.numeric_features and not self.means:
            raise RuntimeError(
                "Preprocessor must be fitted before calling transform()."
            )
        exprs = []
        for c in self.features:
            if c == HAND_COL:
                exprs.append(
                    pl.col(HAND_COL)
                    .cast(pl.String)
                    .replace_strict(HAND_ENCODING, default=self.hand_default, return_dtype=pl.Float64)
                    .alias(HAND_COL)
                )
            elif c == HOUSE_COL:
                exprs.append(
                    pl.col(HOUSE_COL)
                    .cast(pl.String)
                )
            else:
                exprs.append(
                    ((self._scale_column(c, impute) - self.means[c]) / self.stds[c])
                    .cast(pl.Float64)
                    .alias(c)
                )
        return df.select(exprs)

    
    def _scale_column(self, c: str, impute: bool) -> pl.Expr:
        """Column expression, missing values replaced by the mean if `impute`."""
        if impute:
            return pl.col(c).fill_null(self.means[c])
        return pl.col(c)
    
    def fit_transform(self, df: pl.DataFrame, hand_default) -> pl.DataFrame:
        """Fit on `df`, then transform it."""
        return self.fit(df).transform(df, hand_default)

    @staticmethod
    def get_houses(df: pl.DataFrame) -> list[str]:
        """Sorted list of the houses present in the frame."""
        return sorted(df[HOUSE_COL].cast(pl.String).drop_nulls().unique().to_list())

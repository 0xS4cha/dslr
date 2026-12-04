import math
import time
from dataclasses import dataclass, fields, replace
from itertools import combinations
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import ks_2samp

from .config import TrainingConfig
from .model import TrainingMetadata
from .preprocess_data import COURSE_COLS, HOUSE_COL, SCHEMA, SELECTABLE_FEATURES, Preprocessor
from .train import OPTIMIZERS, make_optimizer, sigmoid, stratified_split, with_bias


@dataclass(frozen=True)
class RunParams:
    features: tuple[str, ...]
    optimizer: str
    learning_rate: float
    iterations: int
    epochs: int
    batch_size: int
    val_split: float
    hand_default: float
    seed: int

    @classmethod
    def from_training(cls, t: TrainingConfig | None = None) -> "RunParams":
        """Build run parameters from the training section of a config."""
        t = t or TrainingConfig()
        return cls(
            features=tuple(t.features),
            optimizer=t.optimizer,
            learning_rate=float(t.learning_rate),
            iterations=int(t.iterations),
            epochs=int(t.epochs),
            batch_size=int(t.batch_size),
            val_split=float(t.val_split),
            hand_default=float(t.hand_default),
            seed=int(t.seed),
        )

    @classmethod
    def tunable(cls) -> dict[str, type]:
        """Parameters that can be swept, with their type."""
        return {f.name: f.type for f in fields(cls) if f.name != "features"}

    @classmethod
    def parse_values(cls, param: str, text: str) -> list:
        """Parse a comma-separated list of values for `param`."""
        cast = cls.tunable().get(param)
        if cast is None:
            raise ValueError(f"cannot sweep {param!r}")
        values = []
        for raw in (text or "").replace(";", ",").split(","):
            raw = raw.strip()
            if not raw:
                continue
            try:
                values.append(cast(float(raw)) if cast is int else cast(raw))
            except ValueError:
                raise ValueError(f"invalid value for {param}: {raw!r}") from None
        if not values:
            raise ValueError("give at least one value")
        return list(dict.fromkeys(values))

    def validate(self) -> "RunParams":
        """Raise ValueError if a parameter is out of range, else return self."""
        if not self.features:
            raise ValueError("select at least one feature")
        if self.optimizer not in OPTIMIZERS:
            raise ValueError(f"unknown optimizer {self.optimizer!r}")
        if not (self.learning_rate > 0 and math.isfinite(self.learning_rate)):
            raise ValueError("learning rate must be > 0")
        for name in ("iterations", "epochs", "batch_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        if not 0 <= self.val_split < 1:
            raise ValueError("val_split must be in [0, 1[")
        return self

    def active(self) -> dict[str, object]:
        """The parameters that actually influence this run."""
        out: dict[str, object] = {
            "optimizer": self.optimizer,
            "learning_rate": self.learning_rate,
        }
        if self.optimizer == "batch":
            out["iterations"] = self.iterations
        else:
            out["epochs"] = self.epochs
        if self.optimizer == "minibatch":
            out["batch_size"] = self.batch_size
        out["val_split"] = self.val_split
        if "Best Hand" in self.features:
            out["hand_default"] = self.hand_default
        out["seed"] = self.seed
        out["features"] = len(self.features)
        return out

    def updates_per_house(self, n_rows: int) -> int:
        """Number of weight updates one house's classifier will get."""
        if self.optimizer == "batch":
            return self.iterations
        if self.optimizer == "sgd":
            return self.epochs * n_rows
        return self.epochs * math.ceil(n_rows / self.batch_size)

    def metadata(self, houses: list[str]) -> TrainingMetadata:
        """Convert to the TrainingMetadata used by the optimizers."""
        return TrainingMetadata(
            houses=houses,
            columns=list(self.features),
            seed=self.seed,
            learning_rate=self.learning_rate,
            iterations=self.iterations,
            epochs=self.epochs,
            batch_size=self.batch_size,
            optimizer=self.optimizer,
            hand_default=self.hand_default,
            val_split=self.val_split,
        )


class _Tracer:
    """Keeps ~max_points weight snapshots, evenly spaced in weight updates."""

    def __init__(self, n_rows: int, total_updates: int, max_points: int) -> None:
        """Prepare a tracer for `total_updates` updates on `n_rows` samples."""
        self.n_rows = n_rows
        self.total = total_updates
        self.stride = max(1, total_updates // max(1, max_points))
        self.count = 0
        self.samples = 0
        self.weights: list[np.ndarray] = []
        self.epochs: list[float] = []
        self.updates: list[int] = []

    def start(self, w: np.ndarray) -> None:
        """Record the initial weights."""
        self._keep(w)

    def __call__(self, w: np.ndarray, batch: int) -> None:
        """Called after each update; keep a snapshot every `stride` updates."""
        self.count += 1
        self.samples += batch
        if self.count % self.stride == 0 or self.count == self.total:
            self._keep(w)

    def _keep(self, w: np.ndarray) -> None:
        """Store a copy of the weights and the current progress."""
        self.weights.append(w.copy())
        self.epochs.append(self.samples / self.n_rows)
        self.updates.append(self.count)


@dataclass
class RunResult:
    params: RunParams
    houses: list[str]
    weight_names: list[str]
    weights: dict[str, np.ndarray]
    epochs: np.ndarray
    updates: np.ndarray
    train_cost: dict[str, np.ndarray]
    val_cost: dict[str, np.ndarray] | None
    train_acc: np.ndarray
    val_acc: np.ndarray | None
    confusion: np.ndarray
    confusion_on: str
    duration: float
    n_train: int
    n_val: int

    @property
    def train_accuracy(self) -> float:
        """Final train accuracy."""
        return float(self.train_acc[-1])

    @property
    def val_accuracy(self) -> float | None:
        """Final validation accuracy, None without a validation split."""
        return None if self.val_acc is None else float(self.val_acc[-1])

    @property
    def score(self) -> float:
        """Validation accuracy when available, train accuracy otherwise."""
        return self.val_accuracy if self.val_accuracy is not None else self.train_accuracy

    def mean_cost(self, split: str = "train") -> np.ndarray | None:
        """Cost curve averaged over the houses for one split."""
        costs = self.train_cost if split == "train" else self.val_cost
        if costs is None:
            return None
        return np.mean(np.stack([costs[h] for h in self.houses]), axis=0)

    @property
    def final_train_cost(self) -> float:
        """Last value of the mean train cost."""
        return float(self.mean_cost("train")[-1])

    @property
    def final_val_cost(self) -> float | None:
        """Last value of the mean validation cost, if any."""
        costs = self.mean_cost("val")
        return None if costs is None else float(costs[-1])

    @property
    def converged_epoch(self) -> float:
        """First epoch where 99% of the total train cost decrease was reached."""
        cost = self.mean_cost("train")
        target = cost[-1] + 0.01 * (cost[0] - cost[-1])
        return float(self.epochs[int(np.argmax(cost <= target))])

    @property
    def total_updates(self) -> int:
        """Total number of weight updates per house."""
        return int(self.updates[-1])


def load_dataset(path: str) -> pl.DataFrame:
    """Load a training CSV and drop the rows without a house."""
    return Preprocessor.load_data(SCHEMA, Path(path)).drop_nulls(HOUSE_COL)


def _labels(df: pl.DataFrame) -> np.ndarray:
    """House labels of a frame as a numpy array."""
    return df[HOUSE_COL].cast(pl.String).to_numpy()


def _curves(
    X: np.ndarray,
    labels: np.ndarray,
    houses: list[str],
    snaps: dict[str, np.ndarray],
    eps: float = 1e-15,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Cost per house, accuracy and final predictions for every weight snapshot."""
    costs: dict[str, np.ndarray] = {}
    scores = []
    for house in houses:
        Z = X @ snaps[house].T
        y = (labels == house).astype(float)[:, None]
        P = np.clip(sigmoid(Z), eps, 1 - eps)
        costs[house] = -(y * np.log(P) + (1 - y) * np.log(1 - P)).mean(axis=0)
        scores.append(Z)
    pred = np.stack(scores).argmax(axis=0)
    truth = np.array([houses.index(label) for label in labels])
    accuracy = (pred == truth[:, None]).mean(axis=0)
    return costs, accuracy, pred[:, -1]


def run_experiment(df: pl.DataFrame, params: RunParams, max_points: int = 250) -> RunResult:
    """Train one run, tracing cost and accuracy curves along the way."""
    params.validate()
    houses = Preprocessor.get_houses(df)
    if params.val_split > 0:
        train_df, val_df = stratified_split(df, params.val_split, params.seed)
    else:
        train_df, val_df = df, None

    prep = Preprocessor(list(params.features), params.hand_default).fit(train_df)
    X = with_bias(prep.transform(train_df, True).to_numpy())
    labels = _labels(train_df)
    optimize = make_optimizer(params.metadata(houses))
    rng = np.random.default_rng(params.seed)
    total = params.updates_per_house(len(X))

    snaps: dict[str, np.ndarray] = {}
    tracer = None
    start = time.perf_counter()
    for house in houses:
        y = (labels == house).astype(float)
        w = np.zeros(X.shape[1])
        tracer = _Tracer(len(X), total, max_points)
        tracer.start(w)
        optimize(X, y, w, rng, tracer)
        snaps[house] = np.stack(tracer.weights)
    duration = time.perf_counter() - start

    train_cost, train_acc, train_pred = _curves(X, labels, houses, snaps)
    val_cost = val_acc = None
    conf_truth, conf_pred, conf_on = labels, train_pred, "train"
    if val_df is not None:
        Xv = with_bias(prep.transform(val_df, True).to_numpy())
        val_labels = _labels(val_df)
        val_cost, val_acc, val_pred = _curves(Xv, val_labels, houses, snaps)
        conf_truth, conf_pred, conf_on = val_labels, val_pred, "validation"

    confusion = np.zeros((len(houses), len(houses)), dtype=int)
    for t, p in zip(conf_truth, conf_pred):
        confusion[houses.index(t), p] += 1

    return RunResult(
        params=params,
        houses=houses,
        weight_names=["bias", *params.features],
        weights={h: snaps[h][-1] for h in houses},
        epochs=np.array(tracer.epochs),
        updates=np.array(tracer.updates),
        train_cost=train_cost,
        val_cost=val_cost,
        train_acc=train_acc,
        val_acc=val_acc,
        confusion=confusion,
        confusion_on=conf_on,
        duration=duration,
        n_train=len(train_df),
        n_val=0 if val_df is None else len(val_df),
    )


def sweep(
    df: pl.DataFrame, base: RunParams, param: str, values: list, max_points: int = 150
) -> list[RunResult]:
    """Run one experiment per value of `param`, the rest staying fixed."""
    return [run_experiment(df, replace(base, **{param: v}), max_points) for v in values]


def feature_ablation(
    df: pl.DataFrame, base: RunParams
) -> tuple[RunResult, dict[str, RunResult], dict[str, RunResult]]:
    """Baseline, one run per removed feature, one run per feature used alone."""
    baseline = run_experiment(df, base, max_points=2)
    dropped = {}
    if len(base.features) > 1:
        for f in base.features:
            kept = tuple(x for x in base.features if x != f)
            dropped[f] = run_experiment(df, replace(base, features=kept), max_points=2)
    solo = {
        f: run_experiment(df, replace(base, features=(f,)), max_points=2)
        for f in SELECTABLE_FEATURES
    }
    return baseline, dropped, solo


def separability(df: pl.DataFrame) -> dict[str, float]:
    """Largest two-sample KS statistic between any pair of houses, per course.

    Low = homogeneous across houses (useless feature), high = discriminative.
    """
    houses = Preprocessor.get_houses(df)
    out = {}
    for course in COURSE_COLS:
        groups = [
            df.filter(pl.col(HOUSE_COL).cast(pl.String) == h)[course].drop_nulls().to_numpy()
            for h in houses
        ]
        out[course] = max(ks_2samp(a, b).statistic for a, b in combinations(groups, 2))
    return out

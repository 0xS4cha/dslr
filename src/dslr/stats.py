import math
from collections.abc import Iterable


def _clean(values: Iterable[float | None]) -> list[float]:
    return [float(v) for v in values if v is not None and not math.isnan(v)]


def count(values: Iterable[float | None]) -> int:
    total = 0
    for _ in _clean(values):
        total += 1
    return total


def mean(values: Iterable[float | None]) -> float:
    data = _clean(values)
    n = count(data)
    if n == 0:
        raise ValueError("mean of an empty sequence")
    return math.fsum(data) / n


def std(values: Iterable[float | None]) -> float:
    data = _clean(values)
    n = count(data)
    if n < 2:
        return 0.0
    mu = mean(data)
    total = 0.0
    for v in data:
        total += (v - mu) ** 2
    return math.sqrt(total / (n - 1))


def minimum(values: Iterable[float | None]) -> float:
    data = _clean(values)
    if not data:
        raise ValueError("min of an empty sequence")
    result = data[0]
    for v in data:
        if v < result:
            result = v
    return result


def maximum(values: Iterable[float | None]) -> float:
    data = _clean(values)
    if not data:
        raise ValueError("max of an empty sequence")
    result = data[0]
    for v in data:
        if v > result:
            result = v
    return result


def percentile(values: Iterable[float | None], q: float) -> float:
    data = sorted(_clean(values))
    n = count(data)
    if n == 0:
        raise ValueError("percentile of an empty sequence")
    rank = (n - 1) * q / 100
    low = math.floor(rank)
    high = math.ceil(rank)
    return data[low] + (data[high] - data[low]) * (rank - low)


def missing(values: Iterable[float | None]) -> int:
    total = 0
    for v in values:
        if v is None or math.isnan(v):
            total += 1
    return total


def variance(values: Iterable[float | None]) -> float:
    return std(values) ** 2


def value_range(values: Iterable[float | None]) -> float:
    data = _clean(values)
    return maximum(data) - minimum(data)


def iqr(values: Iterable[float | None]) -> float:
    data = _clean(values)
    return percentile(data, 75) - percentile(data, 25)


def skewness(values: Iterable[float | None]) -> float:
    data = _clean(values)
    n = count(data)
    if n < 3:
        raise ValueError("skewness needs at least 3 values")
    s = std(data)
    if s == 0:
        return 0.0
    mu = mean(data)
    total = 0.0
    for v in data:
        total += ((v - mu) / s) ** 3
    return total * n / ((n - 1) * (n - 2))


def accuracy(y_true: Iterable[str], y_pred: Iterable[str]) -> float:
    true, pred = list(y_true), list(y_pred)
    if len(true) != len(pred):
        raise ValueError("y_true and y_pred must have the same length")
    if not true:
        raise ValueError("accuracy of an empty sequence")
    correct = 0
    for t, p in zip(true, pred):
        if t == p:
            correct += 1
    return correct / len(true)

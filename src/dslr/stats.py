import math


def _clean(values: list[float | None]) -> list[float]:
    """Drop None and NaN values."""
    return [float(v) for v in values if v is not None and not math.isnan(v)]


def count(values: list[float | None]) -> int:
    """Number of valid values."""
    total = 0
    for _ in _clean(values):
        total += 1
    return total


def mean(values: list[float | None]) -> float:
    """Arithmetic mean of the valid values."""
    data = _clean(values)
    n = count(data)
    if n == 0:
        raise ValueError("mean of an empty sequence")
    return math.fsum(data) / n


def std(values: list[float | None]) -> float:
    """Sample standard deviation (n - 1), 0 with fewer than 2 values."""
    data = _clean(values)
    n = count(data)
    if n < 2:
        return 0.0
    mu = mean(data)
    total = 0.0
    for v in data:
        total += (v - mu) ** 2
    return math.sqrt(total / (n - 1))


def minimum(values: list[float | None]) -> float:
    """Smallest valid value."""
    data = _clean(values)
    if not data:
        raise ValueError("min of an empty sequence")
    result = data[0]
    for v in data:
        if v < result:
            result = v
    return result


def maximum(values: list[float | None]) -> float:
    """Largest valid value."""
    data = _clean(values)
    if not data:
        raise ValueError("max of an empty sequence")
    result = data[0]
    for v in data:
        if v > result:
            result = v
    return result


def percentile(values: list[float | None], q: float) -> float:
    """q-th percentile with linear interpolation."""
    data = sorted(_clean(values))
    n = count(data)
    if n == 0:
        raise ValueError("percentile of an empty sequence")
    rank = (n - 1) * q / 100
    low = math.floor(rank)
    high = math.ceil(rank)
    return data[low] + (data[high] - data[low]) * (rank - low)


def missing(values: list[float | None]) -> int:
    """Number of None or NaN values."""
    total = 0
    for v in values:
        if v is None or math.isnan(v):
            total += 1
    return total


def variance(values: list[float | None]) -> float:
    """Sample variance."""
    return std(values) ** 2


def value_range(values: list[float | None]) -> float:
    """Max minus min."""
    data = _clean(values)
    return maximum(data) - minimum(data)


def iqr(values: list[float | None]) -> float:
    """Interquartile range (75th - 25th percentile)."""
    data = _clean(values)
    return percentile(data, 75) - percentile(data, 25)


def skewness(values: list[float | None]) -> float:
    """Adjusted Fisher-Pearson skewness."""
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


def accuracy(y_true: list[str], y_pred: list[str]) -> float:
    """Fraction of predictions equal to the true labels."""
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

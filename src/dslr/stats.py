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
    total = 0.0
    for v in data:
        total += v
    return total / n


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

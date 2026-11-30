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
    """Sample standard deviation (ddof=1)."""
    data = _clean(values)
    n = count(data)
    if n < 2:
        return 0.0
    mu = mean(data)
    total = 0.0
    for v in data:
        total += (v - mu) ** 2
    return math.sqrt(total / (n - 1))

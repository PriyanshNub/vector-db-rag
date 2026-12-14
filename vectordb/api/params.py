"""Read and validate values that arrive in requests."""
import math
from typing import Any, List


def to_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def to_text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def to_vector(values: Any) -> List[float]:
    """A list of finite floats. Accepts "1,2,3" or a JSON array.

    Entries that are not numbers are skipped, so the caller's length check
    rejects the request.
    """
    if isinstance(values, str):
        values = values.split(",")
    if not isinstance(values, list):
        return []
    result = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(number):
            result.append(number)
    return result


def round_vector(vector: List[float]) -> List[float]:
    """Keep responses small."""
    return [round(x, 4) for x in vector]

"""Numerical conversion with explicit handling of underspecified input."""
import math

import numpy as np


def number(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("The selected observations produced a non-finite statistic.")
    return round(value, 6)


def integer(value) -> int:
    """Coerce a discrete tick (bool excluded) to int, rejecting fractional input."""
    if isinstance(value, bool):
        raise ValueError("Boolean is not a valid discrete tick.")
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if not text:
        raise ValueError("Empty value is not a valid integer.")
    parsed = int(text)  # raises ValueError for non-integral strings
    return parsed


def matrix(rows, fields):
    return np.asarray([[row[field] for field in fields] for row in rows], dtype=float)


def binary_labels(rows, field):
    target = matrix(rows, [field]).ravel().astype(int)
    if np.min(np.bincount(target, minlength=2)) < 5:
        raise ValueError(f"{field} must include at least five observations for each label.")
    return target


def sample_records(rows, scores, flags, metric):
    return [
        {"id": row["id"], metric: number(score), "review": bool(flag)}
        for row, score, flag in zip(rows, scores, flags)
    ]

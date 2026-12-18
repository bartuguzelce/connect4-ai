"""Fuzzy evaluation for Connect Four."""

from collections.abc import Iterator

import numpy as np

from c4.config import COLS
from c4.features import WINDOWS

THREAT_LEVELS = ("low", "medium", "high")

# Rows represent our threat level. Columns represent the opponent's.
THREAT_RULES = (
    ("neutral", "disadvantage", "strong_disadvantage"),
    ("advantage", "neutral", "disadvantage"),
    ("strong_advantage", "advantage", "neutral"),
)

OUTPUT_POINTS = np.linspace(-1.0, 1.0, 201)
OUTPUT_CENTERS = {
    "strong_disadvantage": -1.0,
    "disadvantage": -0.5,
    "positional_disadvantage": -0.25,
    "neutral": 0.0,
    "positional_advantage": 0.25,
    "advantage": 0.5,
    "strong_advantage": 1.0,
}
OUTPUT_MEMBERSHIPS = {
    label: np.maximum(0.0, 1.0 - np.abs(OUTPUT_POINTS - center) / 0.5)
    for label, center in OUTPUT_CENTERS.items()
}

# A net center piece contributes as much as two net open-two windows.
CENTER_WEIGHT = 0.5
OPEN_TWO_WEIGHT = 0.25


def _triangular_membership(value: float, left: float, peak: float, right: float) -> float:
    """Return the membership degree for a triangle with left < peak < right."""
    if value <= left or value >= right:
        return 0.0
    if value <= peak:
        return (value - left) / (peak - left)
    return (right - value) / (right - peak)


def _threat_memberships(count: float) -> dict[str, float]:
    """Map an open-three count to low, medium, and high memberships."""
    return {
        "low": max(0.0, 1.0 - count / 2.0),
        "medium": _triangular_membership(count, 0.0, 2.0, 4.0),
        "high": min(1.0, max(0.0, (count - 2.0) / 2.0)),
    }


def _fired_rules(board: np.ndarray, mark: int) -> Iterator[tuple[str, float]]:
    """Yield tactical rules, or positional rules when threat memberships tie."""
    other = 3 - mark
    windows = board.ravel()[WINDOWS]
    own_count = np.count_nonzero(windows == mark, axis=1)
    opponent_count = np.count_nonzero(windows == other, axis=1)
    empty_count = np.count_nonzero(windows == 0, axis=1)
    own = _threat_memberships(np.count_nonzero((own_count == 3) & (empty_count == 1)))
    opponent = _threat_memberships(np.count_nonzero((opponent_count == 3) & (empty_count == 1)))

    if own == opponent:
        two_empty = empty_count == 2
        open_two_diff = np.count_nonzero((own_count == 2) & two_empty) - np.count_nonzero(
            (opponent_count == 2) & two_empty
        )
        center = board[:, COLS // 2]
        center_diff = np.count_nonzero(center == mark) - np.count_nonzero(center == other)
        balance = max(-1.0, min(1.0, CENTER_WEIGHT * center_diff + OPEN_TWO_WEIGHT * open_two_diff))
        yield "positional_disadvantage", max(0.0, -balance)
        yield "neutral", 1.0 - abs(balance)
        yield "positional_advantage", max(0.0, balance)
        return

    for own_level, rule_row in zip(THREAT_LEVELS, THREAT_RULES):
        for opponent_level, output_label in zip(THREAT_LEVELS, rule_row):
            yield output_label, min(own[own_level], opponent[opponent_level])


def mamdani(board: np.ndarray, mark: int) -> float:
    """Evaluate a non-terminal board from mark's perspective."""
    aggregated = np.zeros_like(OUTPUT_POINTS)

    for label, strength in _fired_rules(board, mark):
        if strength > 0.0:
            clipped = np.minimum(strength, OUTPUT_MEMBERSHIPS[label])
            np.maximum(aggregated, clipped, out=aggregated)

    total = aggregated.sum()
    if total == 0.0:
        return 0.0
    return float(np.dot(OUTPUT_POINTS, aggregated) / total)


def sugeno(board: np.ndarray, mark: int) -> float:
    """Evaluate a non-terminal board using zero-order Sugeno inference."""
    weighted_sum = 0.0
    total_strength = 0.0

    for label, strength in _fired_rules(board, mark):
        weighted_sum += strength * OUTPUT_CENTERS[label]
        total_strength += strength

    if total_strength == 0.0:
        return 0.0
    return weighted_sum / total_strength

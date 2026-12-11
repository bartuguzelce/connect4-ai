"""Fuzzy evaluation for Connect Four."""
import numpy as np

from c4.features import FEATURE_NAMES, board_features

MY_OPEN3 = FEATURE_NAMES.index("my_open3")
OPP_OPEN3 = FEATURE_NAMES.index("opp_open3")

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

def _fuzzify_threats(board, mark: int) -> tuple[dict[str, float], dict[str, float]]:
    """Return the threat memberships for mark and its opponent."""
    values = board_features(board, mark)
    own = _threat_memberships(float(values[MY_OPEN3]))
    opponent = _threat_memberships(float(values[OPP_OPEN3]))
    return own, opponent

THREAT_LEVELS = ("low", "medium", "high")

# Rows represent our threat level. Columns represent the opponent's.
THREAT_RULES = (
    ("neutral", "disadvantage", "strong_disadvantage"),
    ("advantage", "neutral", "disadvantage"),
    ("strong_advantage", "advantage", "neutral"),
)

def _rule_strengths(
    own: dict[str, float], opponent: dict[str, float]
) -> dict[str, float]:
    """Combine firing strengths for rules with the same output label."""
    strengths: dict[str, float] = {}

    for own_level, rule_row in zip(THREAT_LEVELS, THREAT_RULES):
        for opponent_level, output_label in zip(THREAT_LEVELS, rule_row):
            firing = min(own[own_level], opponent[opponent_level])
            if firing > 0.0:
                strengths[output_label] = max(strengths.get(output_label, 0.0), firing)

    return strengths

OUTPUT_POINTS = np.linspace(-1.0, 1.0, 201)
OUTPUT_CENTERS = {
    "strong_disadvantage": -1.0,
    "disadvantage": -0.5,
    "neutral": 0.0,
    "advantage": 0.5,
    "strong_advantage": 1.0,
}
OUTPUT_MEMBERSHIPS = {
    label: np.maximum(0.0, 1.0 - np.abs(OUTPUT_POINTS - center) / 0.5)
    for label, center in OUTPUT_CENTERS.items()
}

def mamdani(board: np.ndarray, mark: int) -> float:
    """Evaluate a non-terminal board from mark's perspective."""
    strengths = _rule_strengths(*_fuzzify_threats(board, mark))
    aggregated = np.zeros_like(OUTPUT_POINTS)

    for label, strength in strengths.items():
        clipped = np.minimum(strength, OUTPUT_MEMBERSHIPS[label])
        np.maximum(aggregated, clipped, out=aggregated)

    total = aggregated.sum()
    if total == 0.0:
        return 0.0
    return float(np.dot(OUTPUT_POINTS, aggregated) / total)

def sugeno(board: np.ndarray, mark: int) -> float:
    """Evaluate a non-terminal board using zero-order Sugeno inference."""
    own, opponent = _fuzzify_threats(board, mark)
    weighted_sum = 0.0
    total_strength = 0.0

    for own_level, rule_row in zip(THREAT_LEVELS, THREAT_RULES):
        for opponent_level, output_label in zip(THREAT_LEVELS, rule_row):
            strength = min(own[own_level], opponent[opponent_level])
            weighted_sum += strength * OUTPUT_CENTERS[output_label]
            total_strength += strength

    if total_strength == 0.0:
        return 0.0
    return weighted_sum / total_strength

"""Inverse-probability estimates for one V9 text audit sample or subgroup."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from math import fsum, isfinite


_CELLS = {
    ("yes", True): "tp",
    ("no", True): "fp",
    ("yes", False): "fn",
    ("no", False): "tn",
    ("uncertain", True): "uncertain_positive",
    ("uncertain", False): "uncertain_negative",
}


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def evaluate(rows: Iterable[Mapping]) -> dict[str, int | float | None]:
    """Count news-stock pairs and estimate totals using their inclusion probabilities.

    Pass one reporting group at a time, excluding supplemental targeted checks.
    Only the bounds assign possible yes/no outcomes to uncertain labels.
    """
    weights = {name: [] for name in _CELLS.values()}
    for index, row in enumerate(rows, start=1):
        truth, predicted, probability = row["truth"], row["predicted"], row["probability"]
        if truth not in ("yes", "no", "uncertain"):
            raise ValueError(f"row {index}: invalid truth")
        if not isinstance(predicted, bool):
            raise ValueError(f"row {index}: predicted must be a bool")
        if (
            isinstance(probability, bool)
            or not isinstance(probability, (int, float))
            or not 0 < probability <= 1
            or not isfinite(1 / probability)
        ):
            raise ValueError(f"row {index}: invalid inclusion probability")
        weights[_CELLS[truth, predicted]].append(1 / probability)

    counts = {name: len(group) for name, group in weights.items()}
    estimates = {name: fsum(group) for name, group in weights.items()}
    tp, fp, fn = estimates["tp"], estimates["fp"], estimates["fn"]
    up, un = estimates["uncertain_positive"], estimates["uncertain_negative"]
    selected = tp + fp + up
    # For the lower bounds treat selected unknowns as false, missed ones as true.
    # Reverse both assignments for the upper bounds.
    return {
        **counts,
        "total": sum(counts.values()),
        "predicted_positive": counts["tp"] + counts["fp"] + counts["uncertain_positive"],
        **{f"weighted_{name}": value for name, value in estimates.items()},
        "weighted_total": fsum(estimates.values()),
        "weighted_predicted_positive": selected,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "precision_lower": _ratio(tp, selected),
        "precision_upper": _ratio(tp + up, selected),
        "recall_lower": _ratio(tp, tp + fn + un),
        "recall_upper": _ratio(tp + up, tp + up + fn),
    }

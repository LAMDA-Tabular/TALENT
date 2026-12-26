"""Threshold tuning for binary classification.

Many real-world deployments tune the decision threshold on a held-out
validation set rather than using the default ``argmax`` (i.e. ``0.5`` for
binary classification). This is especially important for imbalanced
datasets where the F1-optimal threshold is often far from ``0.5``.

:func:`tune_threshold` scans a grid with extra resolution near 0 and 1
for highly imbalanced data. Built-in metrics are maximised. A custom
scorer can also specify a cost to minimise.
"""

from __future__ import annotations

from numbers import Integral
from typing import Tuple, Union

from TALENT.benchmark.scoring import Scorer

import numpy as np


class InvalidProbabilityError(ValueError):
    """A predictor supplied invalid class probabilities."""


def validate_probability_values(values: np.ndarray) -> None:
    if not np.all((0 <= values) & (values <= 1)):
        raise InvalidProbabilityError("Expected finite probabilities in [0, 1]")
    if values.ndim == 2 and values.shape[1] > 1 and np.any(~values.any(axis=1)):
        raise InvalidProbabilityError("Each row must assign positive probability to at least one class")


def _positive_class_proba(y_proba: np.ndarray) -> np.ndarray:
    """Coerce ``y_proba`` to a 1D positive-class probability array."""
    y_proba = np.asarray(y_proba, dtype=np.float64)
    validate_probability_values(y_proba)
    if y_proba.ndim == 1:
        return y_proba
    if y_proba.ndim == 2 and y_proba.shape[1] == 2:
        return y_proba[:, 1]
    raise InvalidProbabilityError(
        f"tune_threshold expects binary probabilities, got shape {y_proba.shape}."
    )


def resolve_threshold_metric(metric):
    """Validate the metric before fitting and return its function and direction."""
    from sklearn.metrics import (
        f1_score,
        accuracy_score,
        precision_score,
        recall_score,
        balanced_accuracy_score,
    )

    metric_fns = {
        "f1": lambda y_t, y_p: f1_score(y_t, y_p, zero_division=0),
        "accuracy": accuracy_score,
        "precision": lambda y_t, y_p: precision_score(y_t, y_p, zero_division=0),
        "recall": lambda y_t, y_p: recall_score(y_t, y_p, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score,
    }
    if isinstance(metric, Scorer):
        if metric.response != "labels":
            raise ValueError("A threshold scorer requires response='labels'")
        return metric, metric.greater_is_better
    if not isinstance(metric, str) or metric not in metric_fns:
        raise ValueError(
            f"Unknown metric {metric!r}. Choose one of {sorted(metric_fns)}."
        )
    return metric_fns[metric], True


def tune_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    metric: Union[str, Scorer] = "f1",
    n_thresholds: int = 101,
) -> Tuple[float, float]:
    """Find the decision threshold that optimises ``metric`` on ``(y_true, y_proba)``.

    Parameters
    ----------
    y_true : (N,) ndarray
        Ground-truth binary labels in ``{0, 1}``.
    y_proba : (N,) or (N, 2) ndarray
        Predicted positive-class probability (or full ``(N, 2)`` proba
        array, in which case column 1 is used).
    metric : {"f1", "accuracy", "precision", "recall", "balanced_accuracy"} or Scorer
        Metric to optimise. Defaults to ``"f1"`` because it is meaningful
        on imbalanced data and is the most common choice in tabular work.
    n_thresholds : int, default 101
        Number of thresholds in the mid-range ``[0.01, 0.99]`` grid. The
        helper additionally adds 20 finely-spaced thresholds in each tail
        ``[1e-4, 1e-2]`` and ``[0.99, 1 - 1e-4]`` to handle imbalanced
        problems where the optimum is close to 0 or 1.

    Returns
    -------
    (threshold, score) : Tuple[float, float]
        Optimal threshold (``proba >= threshold`` predicts class 1) and
        the achieved score for that threshold. With no positive examples,
        F1, precision and recall are zero throughout the grid, so use 0.5.
    """
    metric_fn, maximize = resolve_threshold_metric(metric)
    if isinstance(n_thresholds, bool) or not isinstance(n_thresholds, Integral) or n_thresholds < 1:
        raise ValueError("n_thresholds must be a positive integer")
    pos_proba = _positive_class_proba(y_proba)
    y_true = np.asarray(y_true)
    if y_true.ndim == 2 and y_true.shape[1] == 1:
        y_true = y_true[:, 0]
    if not y_true.size or y_true.shape != pos_proba.shape or not np.isin(y_true, (0, 1)).all():
        raise ValueError("Expected one binary label (0 or 1) per probability and at least one row")
    y_true = y_true.astype(int)
    if metric in ("f1", "precision", "recall") and not y_true.any():
        return 0.5, 0.0

    # Dense grid in the middle, fine-grained tails for highly imbalanced data.
    thresholds = np.unique(
        np.concatenate(
            [
                np.linspace(1e-4, 1e-2, 20),
                np.linspace(0.01, 0.99, n_thresholds),
                np.linspace(0.99, 1.0 - 1e-4, 20),
            ]
        )
    )

    best_score = -np.inf if maximize else np.inf
    best_t = 0.5
    for t in thresholds:
        y_pred = (pos_proba >= t).astype(int)
        score = float(metric_fn(y_true, y_pred))
        if (maximize and score > best_score) or (not maximize and score < best_score):
            best_score = score
            best_t = float(t)

    return best_t, float(best_score)

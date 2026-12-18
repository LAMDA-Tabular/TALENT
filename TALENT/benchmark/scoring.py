"""User-defined metrics for tabular predictions and decision thresholds."""

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np


def _task_classes(task, labels):
    """Check the task against the labels available for fitting."""
    if task == "regression":
        return None
    if task not in ("binclass", "multiclass"):
        raise ValueError("task_type must be binclass, multiclass or regression")
    classes = np.unique(labels)
    if task == "binclass" and len(classes) != 2:
        raise ValueError("binclass requires exactly two classes")
    if task == "multiclass" and len(classes) < 3:
        raise ValueError("multiclass requires at least three classes")
    return classes


def mean_prediction_metrics(y_true, prediction):
    """Return observed and predicted means, and their signed difference.

    Pass one predicted value per observation, in target units. For binary
    tasks use positive-class probabilities and targets encoded as 0 or 1.
    A positive bias means underprediction. This is a signed summary, not
    an objective to maximize or a measure of individual prediction error.
    """
    def vector(values):
        array = np.asarray(values, dtype=np.float64)
        if array.ndim == 2 and array.shape[1] == 1:
            array = array[:, 0]
        if array.ndim != 1 or not array.size:
            raise ValueError("Expected a non-empty vector of observations")
        return array

    targets, estimates = vector(y_true), vector(prediction)
    if targets.shape != estimates.shape:
        raise ValueError("Expected one prediction per observation")
    observed, predicted = float(targets.mean()), float(estimates.mean())
    return {
        "ObservedMean": observed,
        "PredictedMean": predicted,
        "CalibrationBias": observed - predicted,
    }


@dataclass(frozen=True)
class Scorer:
    """A named scalar metric of (y_true, response), with an explicit direction.

    Classification labels are integer class indices in sorted training-class
    order. "proba" supplies all probability columns in that same order.
    "prediction" supplies regression predictions in original target units.
    """

    name: str
    func: Callable
    response: Literal["labels", "proba", "prediction"]
    greater_is_better: bool

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip() or not callable(self.func):
            raise ValueError("Scorer requires a nonempty name and a callable")
        if self.response not in ("labels", "proba", "prediction"):
            raise ValueError("response must be labels, proba or prediction")
        if not isinstance(self.greater_is_better, bool):
            raise ValueError("greater_is_better must be a boolean")

    def __call__(self, y_true, response):
        value = np.asarray(self.func(y_true, response))
        if value.ndim != 0 or value.dtype.kind not in "fiu" or not np.isfinite(value):
            raise ValueError(f"Scorer {self.name!r} must return a finite scalar")
        return float(value)

"""Calibration metrics for probabilistic classifiers.

Both metrics here are reported as **lower-is-better**. Perfect calibration
corresponds to a score of ``0.0``.

* :func:`brier_score` — mean squared error between predicted probabilities
  and one-hot encoded ground truth. For binary classification this reduces
  to ``mean((p_pos - y)^2)``.
* :func:`expected_calibration_error` — equal-width bin estimate of
  :math:`E[|P(correct | confidence) - confidence|]`, the standard ECE
  formulation used in (Guo et al., 2017).
"""

from __future__ import annotations

import numpy as np


def _ensure_proba_array(predictions: np.ndarray) -> np.ndarray:
    """Coerce ``predictions`` into an ``(N, K)`` probability array.

    Accepts:
      - 2D array of shape ``(N, K)`` -- returned as-is
      - 1D array of shape ``(N,)`` -- interpreted as positive-class
        probability of a binary task, expanded to ``(N, 2)``
    """
    predictions = np.asarray(predictions, dtype=np.float64)
    if predictions.ndim == 1:
        predictions = np.stack([1.0 - predictions, predictions], axis=1)
    return predictions


def _validate_calibration_inputs(
    y_true: np.ndarray, y_proba: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    y_proba = np.asarray(y_proba)
    half_precision = y_proba.dtype == np.float16
    y_proba = _ensure_proba_array(y_proba)
    y_true = np.asarray(y_true)
    if y_true.ndim == 2 and y_true.shape[1] == 1:
        y_true = y_true[:, 0]
    if y_proba.ndim != 2 or y_true.ndim != 1 or not y_true.size or len(y_proba) != len(y_true):
        raise ValueError("Expected one probability vector per label and at least one label")
    if (y_true.dtype.kind not in "biuf" or not np.isfinite(y_true).all()
            or (y_true < 0).any() or (y_true >= y_proba.shape[1]).any()
            or (y_true.dtype.kind == "f" and (y_true != np.floor(y_true)).any())):
        raise ValueError("Class labels must be finite integer indices in [0, n_classes)")
    # Conversion to float64 cannot recover precision lost when storing FP16 rows.
    totals = y_proba.sum(axis=1, keepdims=True)
    tolerance = np.finfo(np.float16).eps if half_precision else 1e-6
    if (not np.isfinite(y_proba).all() or (y_proba < 0).any() or (y_proba > 1).any()
            or not np.allclose(totals, 1.0, atol=tolerance, rtol=0 if half_precision else 1e-5)):
        raise ValueError("Class probabilities must be finite, lie in [0, 1] and sum to one")
    if half_precision:
        y_proba = y_proba / totals
    return y_true.astype(np.intp, copy=False), y_proba


def brier_score(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Multi-class Brier score (lower is better; perfect = 0).

    For binary classification with ``y_proba`` shape ``(N, 2)``, this is
    equivalent to ``mean((y_proba[:, 1] - y_true) ** 2)``. For ``K``
    classes the multi-class generalisation is
    ``mean(sum((y_proba - one_hot(y_true)) ** 2, axis=1))``.

    Parameters
    ----------
    y_true : (N,) ndarray
        Ground-truth class indices (``0..K-1``).
    y_proba : (N, K) ndarray
        Predicted class probabilities. Each row should sum to ~1.0.
    """
    y_true, y_proba = _validate_calibration_inputs(y_true, y_proba)
    n_classes = y_proba.shape[1]

    if n_classes == 2:
        # Faster path that matches the standard binary Brier definition.
        return float(np.mean((y_proba[:, 1] - y_true) ** 2))

    # Multi-class: sum of squared differences over the one-hot encoding.
    one_hot = np.zeros_like(y_proba)
    one_hot[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((y_proba - one_hot) ** 2, axis=1)))


def expected_calibration_error(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Expected Calibration Error (Guo et al., 2017; lower is better).

    Buckets samples by predicted confidence (max class probability) into
    ``n_bins`` equal-width bins on ``[0, 1]``, and reports the weighted
    average gap between confidence and accuracy inside each bin.

    Parameters
    ----------
    y_true : (N,) ndarray
        Ground-truth class indices.
    y_proba : (N, K) ndarray
        Predicted class probabilities.
    n_bins : int, default 15
        Number of equal-width bins.
    """
    if isinstance(n_bins, (bool, np.bool_)) or not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")
    y_true, y_proba = _validate_calibration_inputs(y_true, y_proba)
    confidences = np.max(y_proba, axis=1)
    predictions = np.argmax(y_proba, axis=1)
    accuracies = (predictions == y_true).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(y_true)
    ece = 0.0

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        # Closed upper edge on the last bin so confidence==1.0 is counted.
        if i == n_bins - 1:
            in_bin = (confidences >= lo) & (confidences <= hi)
        else:
            in_bin = (confidences >= lo) & (confidences < hi)
        n_in = int(in_bin.sum())
        if n_in > 0:
            avg_conf = float(confidences[in_bin].mean())
            avg_acc = float(accuracies[in_bin].mean())
            ece += (n_in / n) * abs(avg_conf - avg_acc)

    return float(ece)

"""Optional cross-validation, reproducible splits and matched comparisons."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .cv import (
        CrossValidationResult, cross_validate, cross_validate_from_dataset,
        iter_shuffled_fold_indices, make_folds,
    )
    from .report import compare_runs, result_record
    from .scoring import mean_prediction_metrics
    from .splits import BenchmarkSplit, make_split, shuffled_holdout_indices, subsample_fold_training_indices

_EXPORTS = {
    "mean_prediction_metrics": ".scoring",
    "BenchmarkSplit": ".splits",
    "make_split": ".splits",
    "shuffled_holdout_indices": ".splits",
    "subsample_fold_training_indices": ".splits",
    "compare_runs": ".report",
    "result_record": ".report",
    "CrossValidationResult": ".cv",
    "cross_validate": ".cv",
    "cross_validate_from_dataset": ".cv",
    "iter_shuffled_fold_indices": ".cv",
    "make_folds": ".cv",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()).union(__all__))

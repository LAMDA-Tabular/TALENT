import math
import warnings
from numbers import Integral, Real

import numpy as np

from TALENT.model.classical_methods.knn import KnnMethod


def _can_stratify(y, fraction):
    """Match the size constraints of sklearn's internal stratified split."""
    if fraction is None:
        return True
    if isinstance(fraction, Integral) and fraction > 0:
        n_val = fraction
    elif isinstance(fraction, Real) and 0 < fraction < 1:
        n_val = math.ceil(len(y) * fraction)
    else:
        return True  # Leave invalid parameter values to sklearn's validator.
    counts = np.unique(y, return_counts=True)[1]
    return counts.min() >= 2 and min(n_val, len(y) - n_val) >= len(counts)


class HistGradientBoostingMethod(KnnMethod):
    """scikit-learn's histogram-based gradient boosting.

    With early stopping it holds out part of the training partition itself; the
    validation partition only scores tuning trials.
    """
    def __init__(self, args, is_regression):
        super().__init__(args, is_regression)

    def construct_model(self, model_config = None):
        if model_config is None:
            model_config = self.args.config['model']
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
        if self.is_regression:
            self.model = HistGradientBoostingRegressor(**model_config,random_state=self.args.seed)
        else:
            self.model = HistGradientBoostingClassifier(**model_config,random_state=self.args.seed)
            if getattr(self, "y", None) is None:
                return
            stopping = self.model.early_stopping
            y = self.y["train"]
            enabled = len(y) > 10_000 if stopping == "auto" else stopping
            if enabled and not _can_stratify(y, self.model.validation_fraction):
                warnings.warn("Disabling early stopping for this training fold because a stratified "
                              "validation split is infeasible.", UserWarning, stacklevel=2)
                self.model.set_params(early_stopping=False)

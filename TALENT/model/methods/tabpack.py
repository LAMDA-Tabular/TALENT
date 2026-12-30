"""TabPack: many MLPs trained in parallel and combined in a greedy ensemble.

Every member samples its own architecture and optimizer settings, so TabPack
performs hyperparameter ensembling inside one fit. The validation partition
drives early stopping and the ensemble selection. Estimator options are read
from ``config['model']``.

Setup:
    pip install 'tabpackage[sklearn]==0.0.2.dev0'
"""

import numpy as np

from TALENT.model.lib.data import data_norm_process
from TALENT.model.methods.foundation_base import SklearnFoundationMethod


class TabPackMethod(SklearnFoundationMethod):
    supports_train_only = False

    def construct_model(self, model_config=None, cat_indices=None):
        try:
            from tabpackage.sklearn import TabPackClassifier, TabPackRegressor
        except ImportError as exc:
            raise ImportError(
                "TabPack requires the optional backend. Install it with "
                "pip install 'tabpackage[sklearn]==0.0.2.dev0'."
            ) from exc

        if model_config is None:
            model_config = self.args.config.get("model", {}) or {}
        metric = "mse" if self.is_regression else "log_loss"
        options = {
            "eval_criterion_metric": metric,
            "ensembles": {"default": {"type": "greedy", "algorithm_metric": metric}},
            "print_progress": False,
            "show_progress_bar": False,
            **model_config,
        }
        estimator = TabPackRegressor if self.is_regression else TabPackClassifier
        self.model = estimator(
            device=str(self.args.device), random_state=self.args.seed, **options
        )

    def _as_frame(self, X, part):
        """Quantile-normalized numerical columns followed by string categories."""
        import pandas as pd

        numerical = [i for i in range(X.shape[1]) if i not in set(self.cat_indices)]
        columns = {}
        if numerical:
            N, self.normalizer = data_norm_process(
                {part: X[:, numerical].astype(np.float64)}, "quantile", self.args.seed,
                None if part == "train" else self.normalizer,
            )
            columns.update({f"num_{i}": N[part][:, j].astype(np.float32)
                            for j, i in enumerate(numerical)})
        columns.update({f"cat_{i}": pd.array(X[:, i].astype(np.int64).astype(str), dtype="string")
                        for i in self.cat_indices})
        return pd.DataFrame(columns)

    def _fit_model(self, X, y):
        train = self._as_frame(X, "train")
        extra = self._as_frame(self._features("val"), "val")
        dtype = np.float32 if self.is_regression else np.int64
        self.model.fit(train, y.astype(dtype), extra_set=(extra, self.y["val"].astype(dtype)))

    def _predict_raw(self, X):
        return super()._predict_raw(self._as_frame(X, "test"))

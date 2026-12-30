"""Local TabSil 1.5 classification and regression with one pretrained checkpoint."""

from pathlib import Path

import numpy as np

from TALENT.model.methods.foundation_base import SklearnFoundationMethod, resolve_n_estimators


_CHECKPOINT_REPO = "aiden-jeon/tabsil-1-5"
_CHECKPOINT_REVISION = "dc1cdfafecbb6e0483309c3e7cf05f4b39777778"


class TabSilMethod(SklearnFoundationMethod):
    def construct_model(self, model_config=None, cat_indices=None):
        try:
            from tabsil import TabSilClassifier, TabSilRegressor
        except ImportError as exc:
            raise ImportError(
                "TabSil requires the optional backend. Install it with "
                "pip install 'tabsil>=0.2.2'."
            ) from exc

        general = self.args.config.get("general", {}) or {}
        if general.get("model_path") is not None:
            checkpoint = Path(general["model_path"]).expanduser()
            if not checkpoint.is_dir():
                raise FileNotFoundError("TabSil's model_path must name an existing model directory.")
            checkpoint = str(checkpoint)
            self.resolved_checkpoint_repo = self.resolved_checkpoint_revision = None
        else:
            revision = general.get("revision") or _CHECKPOINT_REVISION
            checkpoint = f"{_CHECKPOINT_REPO}@{revision}"
            self.resolved_checkpoint_repo = _CHECKPOINT_REPO
            self.resolved_checkpoint_revision = revision
        self.resolved_checkpoint = checkpoint

        options = {
            "n_estimators": resolve_n_estimators(self.args, 8),
            "categorical_features_indices": list(cat_indices or []) or None,
            "device": str(self.args.device),
            "random_state": self.args.seed,
        }
        for key in ("train_context", "max_context_rows"):
            if key in general:
                options[key] = general[key]
        estimator = TabSilRegressor if self.is_regression else TabSilClassifier
        self.model = estimator(checkpoint, **options)

    def _fit_model(self, X, y):
        self.model.fit(np.asarray(X, dtype=np.float32), y)

    def _predict_raw(self, X):
        return super()._predict_raw(np.asarray(X, dtype=np.float32))

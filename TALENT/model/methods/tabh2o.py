"""Local TabH2O classification and regression with one pretrained checkpoint."""

from pathlib import Path

import numpy as np

from TALENT.model.methods.foundation_base import SklearnFoundationMethod, resolve_n_estimators


_CHECKPOINT_REPO = "h2oai/tabh2o-v1.1"
_CHECKPOINT_REVISION = "7542639fdcae6b76f9107dee27f5d119b6080e4e"


class TabH2OMethod(SklearnFoundationMethod):
    def construct_model(self, model_config=None, cat_indices=None):
        try:
            from h2ofm import TabH2O
        except ImportError as exc:
            raise ImportError(
                "TabH2O requires the optional backend. Install it with "
                "pip install 'h2ofm>=0.43.1'."
            ) from exc

        general = self.args.config.get("general", {}) or {}
        options = {"device": str(self.args.device)}
        if general.get("model_path") is not None:
            checkpoint = Path(general["model_path"]).expanduser()
            if not checkpoint.exists():
                raise FileNotFoundError(
                    "TabH2O's model_path must name a directory with config.json and model.safetensors."
                )
            checkpoint = str(checkpoint)
            self.resolved_checkpoint_repo = self.resolved_checkpoint_revision = None
        else:
            checkpoint = _CHECKPOINT_REPO
            options["revision"] = general.get("revision") or _CHECKPOINT_REVISION
            self.resolved_checkpoint_repo = _CHECKPOINT_REPO
            self.resolved_checkpoint_revision = options["revision"]
        self.resolved_checkpoint = checkpoint

        self._predict_kwargs = {
            "n_estimators": resolve_n_estimators(self.args, 8),
            "random_state": self.args.seed,
        }
        if not self.is_regression and "softmax_temperature" in general:
            self._predict_kwargs["softmax_temperature"] = general["softmax_temperature"]
        self.model = TabH2O.from_pretrained(checkpoint, **options)

    def _fit_model(self, X, y):
        # The backend reads the labelled context together with the queries.
        self._context = self._as_categorical_frame(X), np.asarray(y)

    def _predict_raw(self, X):
        predict = self.model.regress if self.is_regression else self.model.classify
        result = predict(*self._context, self._as_categorical_frame(X), **self._predict_kwargs)
        return result.mean if self.is_regression else result.probabilities

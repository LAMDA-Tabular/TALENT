"""Local TabAbax classification and regression with pretrained task weights."""

from pathlib import Path

from TALENT.model.methods.foundation_base import SklearnFoundationMethod, resolve_n_estimators


_CHECKPOINT_REPO = "tababax-ai/TabAbax"
_CHECKPOINT_REVISION = "039e4f239d06a4d631e38c15bc23ef195ed8cf79"


class TabAbaxMethod(SklearnFoundationMethod):
    def construct_model(self, model_config=None, cat_indices=None):
        try:
            from tababax import TabAbaxClassifier, TabAbaxRegressor
        except ImportError as exc:
            raise ImportError(
                "TabAbax requires the optional backend. Install it with "
                "pip install 'tababax @ git+https://github.com/tababax-research/TabAbax.git"
                "@1de24dd94ab40dc7671543c5c1575f7c8b908be0'."
            ) from exc

        general = self.args.config.get("general", {}) or {}
        options = {
            "device": str(self.args.device),
            "random_state": self.args.seed,
            "n_estimators": resolve_n_estimators(self.args, 8),
            "checkpoint_revision": general.get("revision") or _CHECKPOINT_REVISION,
        }
        if "context_subsample" in general:
            options["context_subsample"] = general["context_subsample"]
        if general.get("model_path") is not None:
            checkpoint = Path(general["model_path"]).expanduser()
            if not checkpoint.is_file():
                raise FileNotFoundError("TabAbax's model_path must name an existing checkpoint file.")
            options.update(model_path=checkpoint, allow_auto_download=False)

        estimator = TabAbaxRegressor if self.is_regression else TabAbaxClassifier
        self.model = estimator(**options)

    def _fit_model(self, X, y):
        self.model.fit(self._as_categorical_frame(X), y)
        self.resolved_checkpoint = self.model.model_path_
        from_hub = self.model.model_path is None
        self.resolved_checkpoint_repo = _CHECKPOINT_REPO if from_hub else None
        self.resolved_checkpoint_revision = self.model.checkpoint_revision if from_hub else None

    def _predict_raw(self, X):
        return super()._predict_raw(self._as_categorical_frame(X))

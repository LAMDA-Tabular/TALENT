"""Local TabPOINT classification and regression with one pretrained checkpoint."""

from pathlib import Path

from TALENT.model.methods.foundation_base import SklearnFoundationMethod


_CHECKPOINT_REPO = "kingofabs/tabpoint"
_CHECKPOINT_REVISION = "a1086a03f8cad284b420938a80de3176525696c0"


class TabPOINTMethod(SklearnFoundationMethod):
    def construct_model(self, model_config=None, cat_indices=None):
        try:
            from tabpoint import TabPOINTClassifier, TabPOINTRegressor
        except ImportError as exc:
            raise ImportError(
                "TabPOINT requires the optional backend. Install it with "
                "pip install 'tabpoint @ git+https://github.com/rgklab/tabpoint.git"
                "@babf3efe0c4e9ca058ce8b571117621afa6087a6'."
            ) from exc

        general = self.args.config.get("general", {}) or {}
        if "n_estimators" in general:
            raise ValueError(
                "TabPOINT has a fixed number of views. Use general.mode='fast' to halve them."
            )
        if general.get("model_path") is not None:
            checkpoint = Path(general["model_path"]).expanduser()
            if not checkpoint.is_dir():
                raise FileNotFoundError(
                    "TabPOINT's model_path must name a directory with config.json and model.safetensors."
                )
            checkpoint = str(checkpoint)
            self.resolved_checkpoint_repo = self.resolved_checkpoint_revision = None
        else:
            revision = general.get("revision") or _CHECKPOINT_REVISION
            checkpoint = f"{_CHECKPOINT_REPO}@{revision}"
            self.resolved_checkpoint_repo = _CHECKPOINT_REPO
            self.resolved_checkpoint_revision = revision
        self.resolved_checkpoint = checkpoint

        options = {"checkpoint": checkpoint, "device": str(self.args.device)}
        for key in ("mode", "large_tables", "batch_rows"):
            if key in general:
                options[key] = general[key]
        estimator = TabPOINTRegressor if self.is_regression else TabPOINTClassifier
        self.model = estimator(**options)

    def _fit_model(self, X, y):
        from tabpoint import load_weights

        # The backend would otherwise load its weights during the first prediction.
        load_weights(self.model.checkpoint, self.model.device)
        self.model.fit(self._as_categorical_frame(X), y)

    def _predict_raw(self, X):
        return super()._predict_raw(self._as_categorical_frame(X))

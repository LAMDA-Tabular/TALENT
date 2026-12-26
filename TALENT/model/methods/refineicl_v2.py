"""Local RefineICL-2 classification and regression with pretrained task weights."""

from pathlib import Path

from TALENT.model.methods.foundation_base import SklearnFoundationMethod


_CHECKPOINT_REPO = "inclusionAI/LingSante-Pulse-RefineICL-2"
_CHECKPOINT_REVISION = "f91ddf9cb99fe7d91e38b8eee359952ea00b6342"


class RefineICLv2Method(SklearnFoundationMethod):
    def construct_model(self, model_config=None, cat_indices=None):
        try:
            from refineicl import RefineICLClassifier, RefineICLRegressor
        except ImportError as exc:
            raise ImportError(
                "RefineICL-2 requires the optional backend. Install it with "
                "pip install 'refineicl @ git+https://huggingface.co/inclusionAI/"
                "LingSante-Pulse-RefineICL-2@4794be330fa7b2c8b76c6100ffdc87688f8af3f2'."
            ) from exc

        general = self.args.config.get("general", {}) or {}
        if "n_estimators" in general:
            raise ValueError("RefineICL-2 has no n_estimators setting.")
        options = {
            "thinking": general.get("thinking", False),
            "device": str(self.args.device),
            "random_state": self.args.seed,
        }
        estimator = RefineICLRegressor if self.is_regression else RefineICLClassifier
        if general.get("model_path") is not None:
            # A directory with config.json and model.safetensors for the current task.
            checkpoint = Path(general["model_path"]).expanduser()
            if not checkpoint.is_dir():
                raise FileNotFoundError("RefineICL-2's model_path must name an existing task directory.")
            self.model = estimator(model_dir=str(checkpoint), **options)
            self.resolved_checkpoint = str(checkpoint)
            self.resolved_checkpoint_repo = self.resolved_checkpoint_revision = None
        else:
            revision = general.get("revision") or _CHECKPOINT_REVISION
            self.model = estimator.from_pretrained(_CHECKPOINT_REPO, revision=revision, **options)
            self.resolved_checkpoint = str(self.model.model_dir)
            self.resolved_checkpoint_repo = _CHECKPOINT_REPO
            self.resolved_checkpoint_revision = revision

    def _fit_model(self, X, y):
        self.model.fit(self._as_categorical_frame(X), y)

    def _predict_raw(self, X):
        return super()._predict_raw(self._as_categorical_frame(X))

"""Local LightPFN 2 classification and regression with pretrained task weights."""

from pathlib import Path

import numpy as np

from TALENT.model.methods.foundation_base import SklearnFoundationMethod, resolve_n_estimators


_CHECKPOINT_REPO = "ueuegio/LightPFN"
_CHECKPOINT_REVISION = "9bada8372358f06ff6db9a4e283f59c6928929ba"


class LightPFNMethod(SklearnFoundationMethod):
    def construct_model(self, model_config=None, cat_indices=None):
        try:
            from lightpfn import LightPFNClassifier, LightPFNRegressor
        except ImportError as exc:
            raise ImportError(
                "LightPFN requires the optional backend. Install it with "
                "pip install 'lightpfn>=2.0.2,<3'."
            ) from exc

        general = self.args.config.get("general", {}) or {}
        options = {
            "device": str(self.args.device),
            "random_state": self.args.seed,
            "n_estimators": resolve_n_estimators(self.args, 8),
        }
        for key in ("max_context", "max_features"):
            if key in general:
                options[key] = general[key]
        if general.get("model_path") is not None:
            # A directory with config.json and model.safetensors for the current task.
            checkpoint = Path(general["model_path"]).expanduser()
            if not checkpoint.exists():
                raise FileNotFoundError("LightPFN's model_path must name an existing checkpoint.")
            options["checkpoint"] = str(checkpoint)
            self.resolved_checkpoint = str(checkpoint)
            self.resolved_checkpoint_repo = self.resolved_checkpoint_revision = None
        else:
            revision = general.get("revision") or _CHECKPOINT_REVISION
            options.update(repo_id=_CHECKPOINT_REPO, revision=revision)
            self.resolved_checkpoint = None
            self.resolved_checkpoint_repo = _CHECKPOINT_REPO
            self.resolved_checkpoint_revision = revision

        estimator = LightPFNRegressor if self.is_regression else LightPFNClassifier
        self.model = estimator(**options)

    def _fit_model(self, X, y):
        categorical = np.zeros(X.shape[1], dtype=bool)
        categorical[self.cat_indices] = True
        self.model.fit(X, y, cat=categorical)

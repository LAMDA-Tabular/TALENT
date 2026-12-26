"""Local FirePFN classification with pretrained weights."""

from pathlib import Path

from TALENT.model.method_registry import download_from_hf_hub
from TALENT.model.methods.foundation_base import SklearnFoundationMethod, resolve_n_estimators


_CHECKPOINT_REPO = "LUHAI/FirePFN"
_CHECKPOINT_REVISION = "30bb0e95b0b1eb19ba7b746b0951c6f0933be7b6"
_CHECKPOINT_FILE = "fire-pfn.ckpt"


class FirePFNMethod(SklearnFoundationMethod):
    def __init__(self, args, is_regression):
        assert is_regression is False, "FirePFN does not support regression."
        super().__init__(args, is_regression)

    def construct_model(self, model_config=None, cat_indices=None):
        try:
            from firepfn import FirePFNClassifier
            from firepfn.encoding import make_dataframe_classifier
        except ImportError as exc:
            raise ImportError(
                "FirePFN requires the optional backend (Python >= 3.12). Install it with "
                "pip install 'FirePFN>=0.0.3'."
            ) from exc
        if self.args.device.type != "cuda":
            raise RuntimeError("FirePFN needs a CUDA GPU because its kernels are written in Triton.")

        general = self.args.config.get("general", {}) or {}
        if general.get("model_path") is not None:
            checkpoint = Path(general["model_path"]).expanduser()
            if not checkpoint.is_file():
                raise FileNotFoundError("FirePFN's model_path must name an existing checkpoint file.")
            self.resolved_checkpoint_repo = self.resolved_checkpoint_revision = None
        else:
            revision = general.get("revision") or _CHECKPOINT_REVISION
            checkpoint = download_from_hf_hub(_CHECKPOINT_REPO, _CHECKPOINT_FILE, revision=revision)
            self.resolved_checkpoint_repo = _CHECKPOINT_REPO
            self.resolved_checkpoint_revision = revision
        self.resolved_checkpoint = str(checkpoint)

        options = {
            "n_estimators": resolve_n_estimators(self.args, 2),
            "device": str(self.args.device),
            "random_state": self.args.seed,
        }
        for key in ("max_context_rows", "max_features", "precision", "softmax_temperature"):
            if key in general:
                options[key] = general[key]
        # The publisher's encoder handles the categorical columns.
        self.model = make_dataframe_classifier(FirePFNClassifier(str(checkpoint), **options))

    def _fit_model(self, X, y):
        self.model.fit(self._as_categorical_frame(X), y)

    def _predict_raw(self, X):
        return super()._predict_raw(self._as_categorical_frame(X))

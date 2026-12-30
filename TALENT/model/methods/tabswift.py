from pathlib import Path

from TALENT.model.method_registry import download_from_hf_hub, resolve_bundled_path
from TALENT.model.methods.foundation_base import SklearnFoundationMethod, resolve_n_estimators


_CHECKPOINT_REPO = "LAMDA-Tabular/TabSwift"
_CHECKPOINT_REVISION = "b829456edb7c41ad93a2851a8df245db362e1c83"
_CHECKPOINT_FILE = "swift.ckpt"


class TabSwiftMethod(SklearnFoundationMethod):
    """TabSwift (bundled copy of the authors' library).

    One checkpoint serves classification and regression. It is used from
    ``TALENT/model/models/models_tabswift/`` when bundled, and otherwise
    downloaded automatically from the Hugging Face Hub.
    """

    def construct_model(self, model_config=None, cat_indices=None):
        try:
            from TALENT.model.lib.tabswift.classifier import TabSwiftClassifier
            from TALENT.model.lib.tabswift.regressor import TabSwiftRegressor
        except ModuleNotFoundError as exc:
            if exc.name != "psutil":
                raise
            raise ImportError("TabSwift requires psutil. Install it with pip install psutil.") from exc

        general = self.args.config.get("general", {}) or {}
        reduction = general.get("feature_reduction", "balanced")
        if reduction not in ("balanced", "pca"):
            raise ValueError("TabSwift general.feature_reduction must be 'balanced' or 'pca'.")
        self.resolved_checkpoint_repo = self.resolved_checkpoint_revision = None
        if general.get("model_path") is not None:
            checkpoint = Path(general["model_path"]).expanduser()
            if not checkpoint.is_file():
                raise FileNotFoundError("TabSwift's model_path must name an existing checkpoint file.")
        else:
            checkpoint = resolve_bundled_path(f"model/models/models_tabswift/{_CHECKPOINT_FILE}")
            if checkpoint is None:
                revision = general.get("revision") or _CHECKPOINT_REVISION
                checkpoint = download_from_hf_hub(_CHECKPOINT_REPO, _CHECKPOINT_FILE, revision=revision)
                self.resolved_checkpoint_repo = _CHECKPOINT_REPO
                self.resolved_checkpoint_revision = revision
        self.resolved_checkpoint = str(checkpoint)

        estimator = TabSwiftRegressor if self.is_regression else TabSwiftClassifier
        self.model = estimator(
            device=self.args.device,
            feature_reduction=reduction,
            random_state=self.args.seed,
            model_path=str(checkpoint),
            n_estimators=resolve_n_estimators(self.args, 16),  # number of ensemble members
            norm_methods=["none", "power"],   # normalization methods to try
            feat_shuffle_method="latin",      # feature permutation strategy
            class_shift=not self.is_regression,  # whether to apply cyclic shifts to class labels
            outlier_threshold=4.0,            # z-score threshold for outlier detection and clipping
            softmax_temperature=0.9,          # controls prediction confidence
            average_logits=True,              # whether ensemble averaging is done on logits or probabilities
            use_hierarchical=True,            # enable hierarchical classification for datasets with many classes
            batch_size=16,                    # process this many ensemble members together (reduce RAM usage)
            use_amp=True,                     # use automatic mixed precision for faster inference
            allow_auto_download=False,        # the checkpoint is resolved above
            verbose=False,                    # print progress messages
        )

    def _fit_model(self, X, y):
        super()._fit_model(X, y)
        # Small feature sets may yield fewer distinct views than requested.
        offsets = self.model.ensemble_generator_.class_shift_offsets_
        self.fitted_n_estimators = sum(len(group) for group in offsets.values())

    def _predict_raw(self, X):
        predictions = super()._predict_raw(X)
        return predictions.reshape(-1) if self.is_regression else predictions

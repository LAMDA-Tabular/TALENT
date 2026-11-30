"""Causilo method.

Causilo (Nums AI, September 2026, arXiv 2609.22866) is a pre-trained
in-context tabular foundation model for classification and regression with a
scikit-learn interface. More than ten classes are handled natively through
error-correcting output codes.

Causilo detects categorical features from column dtypes (it has no
categorical-index argument), so the wrapper passes a DataFrame whose
categorical columns have pandas ``category`` dtype.

The model weights are released under the Causilo License v1.0, which permits
non-commercial research and benchmarking; commercial use requires a separate
license.

Setup:
    pip install -U causilo        # requires PyTorch >= 2.13
"""

from pathlib import Path

from TALENT.model.methods.foundation_base import SklearnFoundationMethod


class CausiloMethod(SklearnFoundationMethod):
    """Causilo (in-context tabular foundation model)."""

    def _ensemble_options(self, general):
        return {"n_estimators": general.get("n_estimators", 8)}

    def construct_model(self, model_config=None, cat_indices=None):
        try:
            from causilo import CausiloClassifier, CausiloRegressor
        except ImportError as e:
            raise ImportError(
                "Causilo requires the `causilo` package (which needs PyTorch >= 2.13). "
                "Install it via: pip install -U causilo"
            ) from e

        general = self.args.config.get('general', {}) or {}
        kwargs = dict(
            random_state=self.args.seed,
            device=str(self.args.device),
            **self._ensemble_options(general),
        )
        for k in ('use_kv_cache', 'retain_preprocessing'):
            if k in general:
                kwargs[k] = general[k]
        checkpoint = general.get('model_path') or general.get('checkpoint_path')
        if checkpoint is not None:
            kwargs['checkpoint_path'] = checkpoint
        model_cls = CausiloRegressor if self.is_regression else CausiloClassifier
        self.model = model_cls(**kwargs)

    def _fit_model(self, X, y):
        self.model.fit(self._as_categorical_frame(X), y)
        source = getattr(getattr(self.model, "_engine", None), "source", None)
        self.resolved_checkpoint = self.resolved_checkpoint_repo = self.resolved_checkpoint_revision = None
        self.resolved_model_version = None
        if not isinstance(getattr(source, "architecture", None), str):
            return
        self.resolved_model_version = source.architecture.removeprefix("causilo-v")
        if hasattr(source, "weights"):
            self.resolved_checkpoint = str(source.weights)
            return
        from huggingface_hub import try_to_load_from_cache

        filename = f"{source.folder}/model.safetensors"
        self.resolved_checkpoint_repo = source.repository
        self.resolved_checkpoint_revision = source.revision
        cached = try_to_load_from_cache(source.repository, filename, revision=source.revision)
        self.resolved_checkpoint = str(cached) if isinstance(cached, (str, Path)) else None

    def _predict_raw(self, X):
        return super()._predict_raw(self._as_categorical_frame(X))


class _VersionedCausiloMethod(CausiloMethod):
    """Use the requested architecture and report the task-specific weights used."""

    def _ensemble_options(self, general):
        try:
            from causilo.model_selection import select_checkpoint
        except ImportError as exc:
            raise ImportError("Versioned Causilo methods require the optional package causilo>=1.5.0") from exc

        task = "regression" if self.is_regression else "classification"
        checkpoint = general.get("model_path") or general.get("checkpoint_path")
        release = select_checkpoint(self.model_version, task)
        if not checkpoint and release.revision != self.release_revision:
            raise ValueError(
                f"The installed causilo package selects a different checkpoint for {self.model_version}. "
                f"Use the weights at {release.repository}@{self.release_revision} via general.model_path."
            )
        source = select_checkpoint(self.model_version, task, checkpoint) if checkpoint else release
        if source.architecture != release.architecture:
            raise ValueError(f"This method requires a Causilo {self.model_version} checkpoint")
        options = {k: general[k] for k in ("mode", "n_estimators") if k in general}
        if "max_context" in general:
            if self.model_version == "1.0":
                raise ValueError("max_context is available for Causilo 1.5")
            options["max_context"] = general["max_context"]
        return {"model_version": self.model_version, **options}


class Causilo10Method(_VersionedCausiloMethod):
    model_version = "1.0"
    release_revision = "94f2bd91db0737d4da59f347910662905ecb5a09"


class Causilo15Method(_VersionedCausiloMethod):
    model_version = "1.5"
    release_revision = "4ca2275bae85014a19422e8c18fcf8f24c5c14e1"

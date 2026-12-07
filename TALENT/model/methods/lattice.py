"""Lattice and Lattice-tiny inference with task-specific released weights."""

from pathlib import Path

from TALENT.benchmark.measurement import timed_call
from TALENT.model.method_registry import download_from_hf_hub
from TALENT.model.methods.foundation_base import SklearnFoundationMethod, resolve_n_estimators


class LatticeMethod(SklearnFoundationMethod):
    model_size = "default"
    checkpoint_repo = "hachure-ai/Lattice"
    checkpoint_revision = "v1.0.1"

    def construct_model(self, model_config=None, cat_indices=None):
        try:
            from lattice import LatticeClassifier, LatticeRegressor
        except ImportError as exc:
            raise ImportError(
                "Lattice requires the optional backend. Install it via "
                "pip install 'hachure-lattice>=1.0.1'."
            ) from exc

        general = self.args.config.get("general", {}) or {}
        estimator = LatticeRegressor if self.is_regression else LatticeClassifier
        filename = "reg.ckpt" if self.is_regression else "cls.ckpt"
        model_path = general.get("model_path")
        self.resolved_checkpoint_repo = self.resolved_checkpoint_revision = None
        if model_path is None:
            model_path = timed_call(
                "load_seconds", download_from_hf_hub,
                self.checkpoint_repo, filename, revision=self.checkpoint_revision,
            )
            self.resolved_checkpoint_repo = self.checkpoint_repo
            self.resolved_checkpoint_revision = self.checkpoint_revision
        else:
            model_path = Path(model_path).expanduser().absolute()
            if not model_path.is_file():
                raise FileNotFoundError(f"Lattice checkpoint is not a file: {model_path}")

        self.model = estimator(
            model_path=model_path,
            model_size=self.model_size,
            n_estimators=resolve_n_estimators(self.args, default=8),
            device=str(self.args.device),
            random_state=self.args.seed,
            categorical_indices=cat_indices,
        )
        self.resolved_checkpoint = str(model_path)


class LatticeTinyMethod(LatticeMethod):
    model_size = "tiny"
    checkpoint_repo = "hachure-ai/Lattice-tiny"

"""Local FirePFN classification with pretrained weights."""

import hashlib
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from TALENT.model.method_registry import download_from_hf_hub
from TALENT.model.methods.foundation_base import SklearnFoundationMethod, resolve_n_estimators


_CHECKPOINT_REPO = "LUHAI/FirePFN"
_CHECKPOINT_REVISION = "30bb0e95b0b1eb19ba7b746b0951c6f0933be7b6"
_CHECKPOINT_FILE = "fire-pfn.ckpt"
# LFS size and SHA-256 of the classifier release at _CHECKPOINT_REVISION.
_CHECKPOINT_BYTES = 223_007_524
_CHECKPOINT_SHA256 = "26bf4c1c167187a974bd1d32e22328b3d400a108912806bc0cd0bf4440727238"


@lru_cache(maxsize=1)
def _release_directory():
    # FirePFN loads lazily and caches by pathname. Reuse one private path
    # across folds so the backend can reuse the same model on each device.
    return TemporaryDirectory(prefix="talent-firepfn-")


def _verified_release(source):
    """Only expose the exact verified bytes to the backend's pickle loader."""
    from TALENT.benchmark.checkpoint import atomic_file

    target = Path(_release_directory().name) / f"{_CHECKPOINT_SHA256}.ckpt"
    digest = hashlib.sha256()
    with Path(source).open("rb") as stream, atomic_file(target) as snapshot:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            if snapshot.tell() + len(chunk) > _CHECKPOINT_BYTES:
                raise ValueError("FirePFN checkpoint exceeds the size of the pinned classifier release.")
            digest.update(chunk)
            snapshot.write(chunk)
        if digest.hexdigest() != _CHECKPOINT_SHA256:
            raise ValueError("FirePFN checkpoint SHA-256 does not match the pinned classifier release.")
    return target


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
        revision = general.get("revision") or _CHECKPOINT_REVISION
        if revision != _CHECKPOINT_REVISION:
            raise ValueError(f"FirePFN only supports verified revision {_CHECKPOINT_REVISION}.")
        if general.get("model_path") is not None:
            checkpoint = Path(general["model_path"]).expanduser()
            if not checkpoint.is_file():
                raise FileNotFoundError("FirePFN's model_path must name an existing checkpoint file.")
            self.resolved_checkpoint_repo = self.resolved_checkpoint_revision = None
        else:
            checkpoint = download_from_hf_hub(_CHECKPOINT_REPO, _CHECKPOINT_FILE, revision=revision)
            self.resolved_checkpoint_repo = _CHECKPOINT_REPO
            self.resolved_checkpoint_revision = revision
        verified = _verified_release(checkpoint)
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
        self.model = make_dataframe_classifier(FirePFNClassifier(str(verified), **options))

    def _fit_model(self, X, y):
        self.model.fit(self._as_categorical_frame(X), y)

    def _predict_raw(self, X):
        return super()._predict_raw(self._as_categorical_frame(X))

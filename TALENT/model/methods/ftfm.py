"""Local FTFM classification with pretrained weights."""

from pathlib import Path

from TALENT.model.methods.foundation_base import SklearnFoundationMethod, resolve_n_estimators


_CHECKPOINT_REPO = "josifgrabocka/ftfm"
_CHECKPOINT_REVISION = "a8362b12392a80d2e4618e91e6ce02b0bed2781d"


class FTFMMethod(SklearnFoundationMethod):
    def __init__(self, args, is_regression):
        assert is_regression is False, "FTFM has no released regression weights."
        super().__init__(args, is_regression)

    def construct_model(self, model_config=None, cat_indices=None):
        try:
            from ftfm.ensemble import FTFMEnsembleClassifier
            from ftfm.hub import download_checkpoint
        except ImportError as exc:
            raise ImportError(
                "FTFM requires the optional backend. Install it with "
                "pip install 'ftfm @ git+https://github.com/machinelearningnuremberg/ftfm-official.git"
                "@7e5e237daa26ef20f0faec1650d000b04de5122e'."
            ) from exc

        general = self.args.config.get("general", {}) or {}
        if general.get("model_path") is not None:
            checkpoint = Path(general["model_path"]).expanduser()
            self.resolved_checkpoint_repo = self.resolved_checkpoint_revision = None
        else:
            revision = general.get("revision") or _CHECKPOINT_REVISION
            checkpoint = download_checkpoint(repo_id=_CHECKPOINT_REPO, revision=revision)
            self.resolved_checkpoint_repo = _CHECKPOINT_REPO
            self.resolved_checkpoint_revision = revision
        for filename in ("config.json", "model.safetensors"):
            if not (Path(checkpoint) / filename).is_file():
                raise FileNotFoundError(f"FTFM checkpoint directory {checkpoint} is missing {filename}.")
        self.resolved_checkpoint = str(checkpoint)

        self.model = FTFMEnsembleClassifier(
            n_estimators=resolve_n_estimators(self.args, 8),
            softmax_temperature=general.get("softmax_temperature", 1.0),
            device=str(self.args.device),
            random_state=self.args.seed,
            model_path=str(checkpoint),
            allow_auto_download=False,
        )

    def _fit_model(self, X, y):
        self.model.fit(X, y, cat_features=self.cat_indices or None)

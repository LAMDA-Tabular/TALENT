"""iLTM: a pretrained hypernetwork fine-tuned on each table.

iLTM combines tree embeddings, a pretrained hypernetwork and retrieval, then
fine-tunes every ensemble member. The validation partition drives early
stopping and scores the tuning trials. Estimator options are read from
``config['model']``, and the search space follows the authors' library.

Setup:
    pip install 'iltm>=0.1.8'
"""

from pathlib import Path

from TALENT.model.methods.foundation_base import SklearnFoundationMethod, resolve_n_estimators


class iLTMMethod(SklearnFoundationMethod):
    supports_tuning = True

    @staticmethod
    def _checkpoint_name(member):
        """Expand local paths without rewriting built-in backend aliases."""
        if not isinstance(member, (str, Path)) or not str(member).strip():
            raise ValueError("An iLTM checkpoint must be a local file or backend alias.")
        path = Path(member).expanduser()
        if path.is_file():
            return str(path)
        if isinstance(member, Path) or path.parent != Path(".") or path.suffix == ".pth":
            raise FileNotFoundError(f"Missing iLTM checkpoint file: {path}")
        return member

    @staticmethod
    def explicit_mix(model):
        """Preserve ordered recipes (including duplicate members) across tuning."""
        mix = model.get("checkpoint_mix")
        if not isinstance(mix, (tuple, list)):
            return None
        if not mix:
            raise ValueError("iLTM checkpoint_mix must contain at least one checkpoint.")
        return [iLTMMethod._checkpoint_name(member) for member in mix]

    @staticmethod
    def local_checkpoint(general, model):
        path = general.get("model_path")
        if path is None:
            checkpoint = model.get("checkpoint")
            if checkpoint is not None:
                name = iLTMMethod._checkpoint_name(checkpoint)
                if Path(name).is_file():
                    path = name
        if path is None:
            return None
        if model.get("checkpoint_mix") is not None:
            raise ValueError("iLTM cannot combine a local checkpoint with checkpoint_mix.")
        path = Path(path).expanduser()
        if not path.is_file():
            raise FileNotFoundError("iLTM's model_path must name an existing .pth checkpoint.")
        return str(path)

    def construct_model(self, model_config=None, cat_indices=None):
        if model_config is None:
            model_config = self.args.config.get("model", {}) or {}
        options = dict(model_config)
        general = self.args.config.get("general", {}) or {}
        local = self.local_checkpoint(general, options)
        recipe = self.explicit_mix(options)
        if recipe is not None:
            options["checkpoint_mix"] = recipe

        try:
            from iltm import iLTMClassifier, iLTMRegressor
        except ImportError as exc:
            raise ImportError(
                "iLTM requires the optional backend. Install it with pip install 'iltm>=0.1.8'."
            ) from exc

        mixed = options.get("checkpoint_mix") is not None
        if mixed:
            options.pop("checkpoint", None)
        elif local is not None:
            options["checkpoint"] = local
        options["n_ensemble"] = resolve_n_estimators(self.args, options.get("n_ensemble", 8))

        estimator = iLTMRegressor if self.is_regression else iLTMClassifier
        self.model = estimator(
            device=str(self.args.device),
            seed=self.args.seed,
            cat_features=list(cat_indices or []) or None,
            **options,
        )
        # The backend resolves aliases to local files. A mix has no single checkpoint.
        self.resolved_checkpoint = None if mixed or self.model.checkpoint is None else str(self.model.checkpoint)
        self.resolved_checkpoint_members = None

    def _fit_model(self, X, y):
        eval_set = None
        if "val" in self.y:
            eval_set = (self._features("val"), self.y["val"])
        self.model.fit(X, y, eval_set=eval_set)
        self.fitted_n_estimators = len(self.model.predictors_)
        if self.model.checkpoint_mix is not None:
            # The recipe may be longer than the ensemble or repeat members.
            self.resolved_checkpoint_members = [
                str(member["checkpoint"]) for member in self.model.predictor_configs_
            ]

    def fit(self, data, info, train=True, config=None):
        super().fit(data, info, train, config)
        if "val" in self.y:
            from TALENT.model.lib.tuning_metric import select_objective
            vres, metric_name = self.metric(self._predict_raw(self._features("val")), self.y["val"], self.y_info)
            self.trlog["best_res"], _ = select_objective(vres, metric_name, self.args, self.is_regression)

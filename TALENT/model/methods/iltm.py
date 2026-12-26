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

    def construct_model(self, model_config=None, cat_indices=None):
        try:
            from iltm import iLTMClassifier, iLTMRegressor
        except ImportError as exc:
            raise ImportError(
                "iLTM requires the optional backend. Install it with pip install 'iltm>=0.1.8'."
            ) from exc

        if model_config is None:
            model_config = self.args.config.get("model", {}) or {}
        options = dict(model_config)
        general = self.args.config.get("general", {}) or {}
        if general.get("model_path") is not None:
            # The file name identifies the matching preprocessing, e.g. xgbrconcat.pth.
            checkpoint = Path(general["model_path"]).expanduser()
            if not checkpoint.is_file():
                raise FileNotFoundError("iLTM's model_path must name an existing .pth checkpoint.")
            options["checkpoint"] = str(checkpoint)
        options.setdefault("checkpoint", "xgbrconcat")
        self.resolved_checkpoint = options["checkpoint"]
        options["n_ensemble"] = resolve_n_estimators(self.args, options.get("n_ensemble", 8))

        estimator = iLTMRegressor if self.is_regression else iLTMClassifier
        self.model = estimator(
            device=str(self.args.device),
            seed=self.args.seed,
            cat_features=list(cat_indices or []) or None,
            **options,
        )

    def _fit_model(self, X, y):
        eval_set = None
        if "val" in self.y:
            eval_set = (self._features("val"), self.y["val"])
        self.model.fit(X, y, eval_set=eval_set)

    def fit(self, data, info, train=True, config=None):
        super().fit(data, info, train, config)
        if "val" in self.y:
            from TALENT.model.lib.tuning_metric import select_objective
            vres, metric_name = self.metric(self._predict_raw(self._features("val")), self.y["val"], self.y_info)
            self.trlog["best_res"], _ = select_objective(vres, metric_name, self.args, self.is_regression)

from TALENT.model.classical_methods.native_categorical import NativeCategoricalMethod

class EBMMethod(NativeCategoricalMethod):
    """Explainable Boosting Machine: an additive model with pairwise interactions.

    EBM holds out part of the training partition in every outer bag for early
    stopping, so the validation partition is only used to score tuning trials.
    """
    def construct_model(self, model_config = None):
        if model_config is None:
            model_config = self.args.config['model']
        try:
            from interpret.glassbox import ExplainableBoostingClassifier, ExplainableBoostingRegressor
        except ImportError as exc:
            raise ImportError("EBM requires the optional backend. Install it with pip install 'interpret>=0.7'.") from exc
        feature_types = ['continuous'] * self.n_num_features + ['nominal'] * self.n_cat_features
        estimator = ExplainableBoostingRegressor if self.is_regression else ExplainableBoostingClassifier
        self.model = estimator(feature_types=feature_types, random_state=self.args.seed, **model_config)

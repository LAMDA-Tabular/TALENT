from TALENT.model.classical_methods.native_categorical import NativeCategoricalMethod

class ChimeraBoostMethod(NativeCategoricalMethod):
    """ChimeraBoost: gradient boosting with oblivious trees and ordered target statistics."""
    def construct_model(self, model_config = None):
        if model_config is None:
            model_config = self.args.config['model']
        try:
            from chimeraboost import ChimeraBoostClassifier, ChimeraBoostRegressor
        except ImportError as exc:
            raise ImportError("ChimeraBoost requires the optional backend. Install it with pip install 'chimeraboost>=0.30.0'.") from exc
        options = dict(model_config)
        if self.is_multiclass and options.get('linear_leaves'):
            # Linear leaves are not available for multiclass tasks.
            options['linear_leaves'] = None
        estimator = ChimeraBoostRegressor if self.is_regression else ChimeraBoostClassifier
        self.model = estimator(random_state=self.args.seed, **options)

    def _fit_model(self, X, y, X_val=None, y_val=None):
        cat_features = [name for name in X.columns if name.startswith('cat_')] or None
        eval_set = None if X_val is None else (X_val, y_val)
        self.model.fit(X, y, cat_features=cat_features, eval_set=eval_set)

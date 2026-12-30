from TALENT.model.classical_methods.native_categorical import NativeCategoricalMethod
import numpy as np

class APLRMethod(NativeCategoricalMethod):
    """Automatic Piecewise Linear Regression: a boosted sum of piecewise linear terms.

    The validation partition selects the number of boosting steps. Without one,
    APLR falls back to its own cross-validation.
    """
    def construct_model(self, model_config = None):
        if model_config is None:
            model_config = self.args.config['model']
        try:
            from aplr import APLRClassifier, APLRRegressor
        except ImportError as exc:
            raise ImportError("APLR requires the optional backend. Install it with pip install 'aplr>=10.26.0'.") from exc
        estimator = APLRRegressor if self.is_regression else APLRClassifier
        self.model = estimator(random_state=self.args.seed, **model_config)

    def _fit_model(self, X, y, X_val=None, y_val=None):
        fit_config = {}
        if X_val is not None:
            import pandas as pd
            # One column per fold: 1 marks fitting rows and -1 validation rows.
            fit_config['cv_observations'] = np.concatenate([np.ones(len(X)), -np.ones(len(X_val))])[:, None]
            X = pd.concat([X, X_val], ignore_index=True)
            y = np.concatenate([y, y_val])
        self.model.fit(X, y, **fit_config)

    def _val_proba(self, X):
        # APLR sorts its class labels as strings, so restore the numerical order.
        order = np.argsort(np.asarray(self.model.get_categories()).astype(int))
        return np.asarray(self.model.predict_proba(X))[:, order]

    def _record_best_res(self, val_features):
        from TALENT.model.lib.tuning_metric import resolve_tune_metric
        if self.is_regression or resolve_tune_metric(self.args) is not None:
            return super()._record_best_res(val_features)
        # predict() returns string labels
        self.trlog['best_res'] = float(np.mean(self._val_proba(val_features).argmax(axis=1) == self.y['val']))

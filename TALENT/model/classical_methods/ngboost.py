from TALENT.model.classical_methods.xgboost import XGBoostMethod

class NGBoostMethod(XGBoostMethod):
    def __init__(self, args, is_regression):
        super().__init__(args, is_regression)
        assert(args.cat_policy != 'indices')

    def construct_model(self, model_config = None):
        if model_config is None:
            model_config = self.args.config['model']
        try:
            from ngboost import NGBClassifier, NGBRegressor
            from ngboost.distns import k_categorical
        except ImportError as exc:
            raise ImportError("NGBoost requires the optional backend. Install it with pip install 'ngboost>=0.7.1'.") from exc
        from sklearn.tree import DecisionTreeRegressor
        options = dict(model_config)
        # Options of the base learner
        tree = {'max_depth': 3}
        tree.update({key: options.pop(key) for key in ('max_depth', 'min_samples_leaf') if key in options})
        options.update(Base=DecisionTreeRegressor(**tree), random_state=self.args.seed, verbose=False)
        if self.is_regression:
            model = NGBRegressor(**options)
        else:
            model = NGBClassifier(Dist=k_categorical(self.d_out), **options)
        self.model = _BestIteration(model)


class _BestIteration:
    """Predict with the best validation iteration, which NGBoost records but does not apply."""
    def __init__(self, model):
        self.model = model
        self.max_iter = None

    def fit(self, X, y, eval_set):
        X_val, y_val = eval_set[0]
        self.model.fit(X, y, X_val=X_val, Y_val=y_val)
        self.max_iter = self.model.best_val_loss_itr + 1
        return self

    def predict(self, X):
        return self.model.predict(X, max_iter=self.max_iter)

    def predict_proba(self, X):
        return self.model.predict_proba(X, max_iter=self.max_iter)

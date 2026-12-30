from TALENT.model.classical_methods.knn import KnnMethod

class FIGSMethod(KnnMethod):
    def __init__(self, args, is_regression):
        super().__init__(args, is_regression)

    def construct_model(self, model_config = None):
        if model_config is None:
            model_config = self.args.config['model']
        try:
            from imodels import FIGSClassifier, FIGSRegressor
        except ImportError as exc:
            raise ImportError("FIGS requires the optional backend. Install it with pip install 'imodels>=3.0.4'.") from exc
        if self.is_regression:
            self.model = FIGSRegressor(**model_config,random_state=self.args.seed)
        else:
            self.model = _FIGSProbabilities(FIGSClassifier(**model_config,random_state=self.args.seed))


class _FIGSProbabilities:
    """FIGS classifier whose tree sums are read as probabilities.

    The trees are fitted to one-hot labels, so their sum already estimates the
    class probabilities. The default predict_proba applies a softmax to it,
    which shrinks every prediction towards the uniform distribution.
    """
    def __init__(self, model):
        self.model = model

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict_proba(self, X):
        proba = self.model.predict_proba(X, use_clipped_prediction=True)
        return proba / proba.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

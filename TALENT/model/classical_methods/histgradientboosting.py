from TALENT.model.classical_methods.knn import KnnMethod

class HistGradientBoostingMethod(KnnMethod):
    """scikit-learn's histogram-based gradient boosting.

    With early stopping it holds out part of the training partition itself; the
    validation partition only scores tuning trials.
    """
    def __init__(self, args, is_regression):
        super().__init__(args, is_regression)

    def construct_model(self, model_config = None):
        if model_config is None:
            model_config = self.args.config['model']
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
        if self.is_regression:
            self.model = HistGradientBoostingRegressor(**model_config,random_state=self.args.seed)
        else:
            self.model = HistGradientBoostingClassifier(**model_config,random_state=self.args.seed)

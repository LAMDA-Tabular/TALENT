from TALENT.model.classical_methods.knn import KnnMethod

class AdaBoostMethod(KnnMethod):
    def __init__(self, args, is_regression):
        super().__init__(args, is_regression)

    def construct_model(self, model_config = None):
        if model_config is None:
            model_config = self.args.config['model']
        from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
        if self.is_regression:
            self.model = AdaBoostRegressor(**model_config,random_state=self.args.seed)
        else:
            self.model = AdaBoostClassifier(**model_config,random_state=self.args.seed)

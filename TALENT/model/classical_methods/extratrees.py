from TALENT.model.classical_methods.knn import KnnMethod

class ExtraTreesMethod(KnnMethod):
    def __init__(self, args, is_regression):
        super().__init__(args, is_regression)

    def construct_model(self, model_config = None):
        if model_config is None:
            model_config = self.args.config['model']
        from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
        if self.is_regression:
            self.model = ExtraTreesRegressor(**model_config,random_state=self.args.seed)
        else:
            self.model = ExtraTreesClassifier(**model_config,random_state=self.args.seed)

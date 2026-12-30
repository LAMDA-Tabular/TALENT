from TALENT.model.classical_methods.knn import KnnMethod

class DecisionTreeMethod(KnnMethod):
    def __init__(self, args, is_regression):
        super().__init__(args, is_regression)

    def construct_model(self, model_config = None):
        if model_config is None:
            model_config = self.args.config['model']
        from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
        if self.is_regression:
            self.model = DecisionTreeRegressor(**model_config,random_state=self.args.seed)
        else:
            self.model = DecisionTreeClassifier(**model_config,random_state=self.args.seed)

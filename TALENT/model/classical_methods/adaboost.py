from TALENT.model.classical_methods.knn import KnnMethod

class AdaBoostMethod(KnnMethod):
    def __init__(self, args, is_regression):
        super().__init__(args, is_regression)

    def construct_model(self, model_config = None):
        if model_config is None:
            model_config = self.args.config['model']
        from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
        from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
        options = dict(model_config)
        if 'max_depth' in options:
            # Depth of the base trees
            tree = DecisionTreeRegressor if self.is_regression else DecisionTreeClassifier
            options['estimator'] = tree(max_depth=options.pop('max_depth'))
        if self.is_regression:
            self.model = AdaBoostRegressor(**options,random_state=self.args.seed)
        else:
            self.model = AdaBoostClassifier(**options,random_state=self.args.seed)

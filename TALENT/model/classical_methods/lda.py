from TALENT.model.classical_methods.knn import KnnMethod

class LDAMethod(KnnMethod):
    def __init__(self, args, is_regression):
        super().__init__(args, is_regression)
        assert(not is_regression)

    def construct_model(self, model_config = None):
        if model_config is None:
            model_config = self.args.config['model']
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        self.model = LinearDiscriminantAnalysis(**model_config)

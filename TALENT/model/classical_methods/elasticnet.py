from TALENT.model.classical_methods.knn import KnnMethod

class ElasticNetMethod(KnnMethod):
    def __init__(self, args, is_regression):
        super().__init__(args, is_regression)
        assert(is_regression)

    def construct_model(self, model_config = None):
        if model_config is None:
            model_config = self.args.config['model']
        from sklearn.linear_model import ElasticNet
        self.model = ElasticNet(**model_config,random_state=self.args.seed)

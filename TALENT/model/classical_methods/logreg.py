from TALENT.model.classical_methods.base import classical_methods
from inspect import signature
import os.path as ops
import pickle
import time

class LogRegMethod(classical_methods):
    supports_train_only = True

    def __init__(self, args, is_regression):
        super().__init__(args, is_regression)
        assert(not is_regression)
        assert(args.cat_policy != 'indices')

    def construct_model(self, model_config = None):
        if model_config is None:
            model_config = self.args.config['model']
        from sklearn.linear_model import LogisticRegression
        # Saved configurations may predate sklearn's removal of penalty.
        # Translate only the constructor arguments, keeping the JSON and HPO
        # configuration intact. Both interfaces default to L2.
        options = dict(model_config)
        if options.get("penalty", "l2") is None:
            options.pop("penalty")
            options["C"] = float("inf")
        elif "penalty" in options and "penalty" not in signature(LogisticRegression).parameters:
            penalty = options.pop("penalty")
            if penalty in ("l1", "l2"):
                options["l1_ratio"] = 1.0 if penalty == "l1" else 0.0
            elif penalty != "elasticnet" or options.get("l1_ratio") is None:
                raise ValueError("Expected l1, l2, elasticnet with l1_ratio, or None for penalty")
        self.model = LogisticRegression(**options, random_state=self.args.seed)
    
    def fit(self, data, info, train=True, config=None):
        super().fit(data, info, train, config)
        # if not train, skip the training process. such as load the checkpoint and directly predict the results
        if not train:
            return
        tic = time.time()
        self.model.fit(self.N['train'], self.y['train'])
        if 'val' in self.y:
            self._record_best_res(self.N['val'])
        time_cost = time.time() - tic
        with open(ops.join(self.args.save_path , 'best-val-{}.pkl'.format(self.args.seed)), 'wb') as f:
            pickle.dump(self.model, f)
        return time_cost
        
    
    def predict(self, data, info, model_name):
        N, C, y = data
        with open(ops.join(self.args.save_path , 'best-val-{}.pkl'.format(self.args.seed)), 'rb') as f:
            self.model = pickle.load(f)
        self.data_format(False, N, C, y)
        test_label = self.y_test
        test_logit = self.model.predict_proba(self.N_test)
        vres, metric_name = self.metric(test_logit, test_label, self.y_info)
        return vres, metric_name, test_logit

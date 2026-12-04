from TALENT.model.classical_methods.base import classical_methods
from copy import deepcopy
import os.path as ops
import pickle
from TALENT.model.lib.data import (
    Dataset,
)
from TALENT.model.utils import (
    get_device
)
import numpy as np
import time
import torch
from sklearn.metrics import accuracy_score, mean_squared_error

class CatBoostMethod(classical_methods):
    supports_train_only = True

    def __init__(self, args, is_regression):
        self.args = args
        print(args.config)
        self.is_regression = is_regression
        self.D = None
        self.args.device = get_device(getattr(args, "device", None))
        self.trlog = {}
        assert(args.cat_policy == 'indices')

    def fit(self, data, info, train=True, config=None):
        N, C, y = data
        self.D = Dataset(N, C, y, info)
        self.N, self.C, self.y = self.D.N, self.D.C, self.D.y
        self.is_binclass, self.is_multiclass, self.is_regression = self.D.is_binclass, self.D.is_multiclass, self.D.is_regression
        self.n_num_features, self.n_cat_features = self.D.n_num_features, self.D.n_cat_features
        
        model_config = None
        if config is not None:
            self.reset_stats_withconfig(config)
            model_config = config['model']
        
        if model_config is None:
            model_config = self.args.config['model']
        self.data_format(is_train = True)
        from catboost import CatBoostClassifier, CatBoostRegressor
        
        cat_features = list(range(self.n_num_features, self.n_num_features + self.n_cat_features))
        def features(part):
            if self.C is None:
                return self.N[part]
            if self.N is None:
                return self.C[part]
            return np.concatenate([self.N[part], self.C[part].astype(str)], axis=1)

        X_train = features('train')
        # Only request GPU training when CUDA is actually available; otherwise
        # CatBoost raises a hard error on machines with no compatible GPU.
        if self.args.device.type == 'cuda' and self.args.gpu not in ('cpu', '') and torch.cuda.is_available():
            task_type = 'GPU'
        else:
            task_type = 'CPU'
        options = dict(model_config)
        fit_config = deepcopy(self.args.config['fit'])
        has_validation = 'val' in self.y
        if not has_validation:
            if fit_config.get('eval_set') is not None:
                raise ValueError("An external eval_set is incompatible with train-only fitting")
            for key in ('early_stopping_rounds', 'od_type', 'od_wait', 'od_pval', 'use_best_model'):
                options.pop(key, None)
                fit_config.pop(key, None)
            self.args.config = {**self.args.config, 'model': options.copy(), 'fit': fit_config.copy()}
        options.setdefault("allow_writing_files", False)
        estimator = CatBoostRegressor if self.is_regression else CatBoostClassifier
        self.model = estimator(**options, task_type=task_type, random_state=self.args.seed,
                               cat_features=cat_features)
        # if not train, skip the training process. such as load the checkpoint and directly predict the results
        if not train:
            return
        fit_config.pop('n_bins')
        if has_validation:
            X_val = features('val')
            fit_config['eval_set'] = (X_val, self.y['val'])
        tic = time.time()
        self.model.fit(X_train, self.y['train'],**fit_config)
        if has_validation:
            self._record_best_res(X_val)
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
        if self.C_test is None:
            test_data = self.N_test
        elif self.N_test is None:
            test_data = self.C_test.astype(str)
        else:
            test_data = np.concatenate([self.N_test, self.C_test.astype(str)], axis=1)
        if self.is_regression:
            test_logit = self.model.predict(test_data)
        else:
            test_logit = self.model.predict_proba(test_data)
        vres, metric_name = self.metric(test_logit, test_label, self.y_info)
        # Denormalize regression predictions back to original scale for the returned value
        if self.is_regression and self.y_info.get('policy') == 'mean_std':
            test_logit = test_logit * self.y_info['std'] + self.y_info['mean']
        return vres, metric_name, test_logit

from TALENT.model.classical_methods.base import classical_methods
from TALENT.model.utils import get_device
import os.path as ops
import pickle
import time

class NativeCategoricalMethod(classical_methods):
    """Base class for classical estimators that encode categorical features themselves.

    The estimators receive a DataFrame with the numerical columns first and the
    categorical columns as strings. Subclasses implement ``construct_model`` and
    may override ``_fit_model`` to use the validation partition.
    """
    supports_train_only = True

    def __init__(self, args, is_regression):
        self.args = args
        print(args.config)
        self.is_regression = is_regression
        self.D = None
        self.args.device = get_device(getattr(args, "device", None))
        self.trlog = {}
        assert(args.cat_policy == 'indices')

    @staticmethod
    def _features(N, C):
        import pandas as pd
        columns = {}
        if N is not None:
            columns.update({f'num_{i}': N[:, i].astype(float) for i in range(N.shape[1])})
        if C is not None:
            columns.update({f'cat_{i}': C[:, i].astype(str).astype(object) for i in range(C.shape[1])})
        return pd.DataFrame(columns)

    def _part(self, part):
        return self._features(None if self.N is None else self.N[part],
                              None if self.C is None else self.C[part])

    def _fit_model(self, X, y, X_val=None, y_val=None):
        self.model.fit(X, y)

    def fit(self, data, info, train=True, config=None):
        super().fit(data, info, train, config)
        # if not train, skip the training process. such as load the checkpoint and directly predict the results
        if not train:
            return
        has_validation = 'val' in self.y
        X_train = self._part('train')
        X_val = self._part('val') if has_validation else None
        tic = time.time()
        self._fit_model(X_train, self.y['train'], X_val, self.y.get('val'))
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
        X_test = self._features(self.N_test, self.C_test)
        if self.is_regression:
            test_logit = self.model.predict(X_test)
        else:
            test_logit = self._val_proba(X_test)
        vres, metric_name = self.metric(test_logit, test_label, self.y_info)
        # Denormalize regression predictions back to original scale for the returned value
        if self.is_regression and self.y_info.get('policy') == 'mean_std':
            test_logit = test_logit * self.y_info['std'] + self.y_info['mean']
        return vres, metric_name, test_logit

import abc
import torch
import numpy as np
import time
import os.path as osp
from numbers import Integral, Real
from tqdm import tqdm
import sklearn.metrics as skm
from sklearn.preprocessing import label_binarize

from TALENT.model.utils import (
    Timer,
    Averager,
    set_seeds,
    get_device,
    check_softmax
)

from TALENT.model.lib.data import (
    Dataset,
    data_nan_process,
    data_enc_process,
    num_enc_process,
    data_norm_process,
    data_label_process,
    data_loader_process,
    get_categories
)


class _BatchNormSampler(torch.utils.data.BatchSampler):
    """Keep every observation when the last training batch would have one row."""

    def __iter__(self):
        batches = super().__iter__()
        for i, batch in enumerate(batches, 1):
            if i == len(self):
                batch.extend(next(batches, []))
            yield batch

    def __len__(self):
        n = len(self.sampler)
        merge = self.batch_size > 1 and n > self.batch_size and n % self.batch_size == 1
        return super().__len__() - int(merge)


class Method(object, metaclass=abc.ABCMeta):
    def __init__(self, args, is_regression):
        """
        :param args: argparse object
        :param is_regression: bool, whether the task is regression or not
        """
        self.args = args
        print(args.config)
        self.is_regression = is_regression
        self.D = None

        self.train_step = 0
        self.val_count = 0
        self.continue_training = True
        self.timer = Timer()

        self.trlog = {}
        self.trlog['args'] = vars(args)
        self.trlog['train_loss'] = []
        self.trlog['best_epoch'] = 0
        self.trlog['best_res'] = self._initial_score()

        self.args.device = get_device(getattr(args, "device", None))


    def _initial_score(self):
        # A real validation score can be zero. Strict trials must replace this
        # sentinel before Optuna can count them as successfully evaluated.
        if getattr(self.args, "require_complete_trials", False):
            return float("nan")
        return 1e10 if self.is_regression else 0

    def reset_stats_withconfig(self, config):
        """
        Reset the training statistics with a new configuration.

        :param config: dict, new configuration
        """
        set_seeds(self.args.seed)
        self.train_step = 0
        self.val_count = 0
        self.continue_training = True
        self.timer = Timer()
        self.config = self.args.config = config
        
        # train statistics
        self.trlog = {}
        self.trlog['args'] = vars(self.args)
        self.trlog['train_loss'] = []
        self.trlog['best_epoch'] = 0
        self.trlog['best_res'] = self._initial_score()


    def resolve_sample_size(self, n_rows):
        """
        Resolve the effective training-row cap for this method.

        Use the registry default unless the caller supplies a count, fraction
        or "all". A model can still select its own support from these rows.
        """
        general = self.args.config.get('general', {}) or {}
        sample_size = general.get('sample_size')
        if sample_size is None:
            from TALENT.model.method_registry import get_method_spec
            try:
                return get_method_spec(self.args.model_type).train_row_limit
            except (KeyError, AttributeError):
                return None
        if isinstance(sample_size, str) and sample_size == "all":
            return None
        if isinstance(sample_size, bool) or not isinstance(sample_size, Real):
            raise ValueError("sample_size must be a positive integer, a fraction in (0, 1], or 'all'")
        if isinstance(sample_size, Integral):
            if sample_size < 1:
                raise ValueError("sample_size must be a positive integer")
        else:
            if not 0 < sample_size <= 1:
                raise ValueError("a fractional sample_size must be in (0, 1]")
            sample_size = int(n_rows * sample_size)
            if sample_size == 0:
                raise ValueError("sample_size selects zero training rows")
        return int(sample_size)


    def subsample_train_rows(self, X, y):
        """
        Cap the training rows at ``resolve_sample_size()`` rows.

        Classification subsamples stratified by label to keep class
        proportions; regression takes a uniform random subset. Both are
        seeded with ``args.seed`` for reproducibility. Returns (X, y)
        unchanged when no cap applies.
        """
        from TALENT.benchmark.measurement import record_support, support_ids

        ids = support_ids()
        if ids is not None:
            from sklearn.utils import _safe_indexing
            if len(ids) != len(y) or len(ids) != X.shape[0]:
                raise ValueError("cannot trace adapter support: input rows differ from the split")
            sample_size = self.resolve_sample_size(len(ids))
            if sample_size is None or len(ids) <= sample_size:
                record_support(len(ids), list(ids))
                return X, y
            indices, selected_y = self._subsample_train_rows(np.arange(len(ids)), y)
            record_support(len(indices), [ids[i] for i in indices])
            return _safe_indexing(X, indices), selected_y
        selected_X, selected_y = self._subsample_train_rows(X, y)
        record_support(len(selected_y))
        return selected_X, selected_y

    def limit_training_context(self, data):
        """Select training rows once before learning preprocessing or fitting."""
        targets = data[2]['train']
        indices, _ = self.subsample_train_rows(np.arange(len(targets)), targets)
        if len(indices) == len(targets):
            return data
        from sklearn.utils import _safe_indexing

        return tuple(
            None if part is None else {**part, 'train': _safe_indexing(part['train'], indices)}
            for part in data
        )

    def _subsample_train_rows(self, X, y):
        sample_size = self.resolve_sample_size(X.shape[0])
        if sample_size is None or X.shape[0] <= sample_size:
            return X, y
        if not self.is_regression:
            from sklearn.model_selection import train_test_split
            from sklearn.utils import _safe_indexing
            from sklearn.utils.validation import assert_all_finite, check_consistent_length, column_or_1d

            labels = column_or_1d(y)
            assert_all_finite(labels)
            check_consistent_length(X, labels)
            classes, counts = np.unique(labels, return_counts=True)
            if sample_size < len(classes):
                raise ValueError(f"sample_size cannot cover all {len(classes)} training classes")
            indices = np.arange(len(labels))
            try:
                chosen, discarded = train_test_split(
                    indices, train_size=sample_size, stratify=labels, random_state=self.args.seed
                )
            except ValueError:
                if counts.min() >= 2 and len(labels) - sample_size >= len(classes):
                    raise
                # Only the sampled partition needs every class.
                chosen, discarded = train_test_split(
                    indices, train_size=sample_size, random_state=self.args.seed
                )
            if len(np.unique(labels[chosen])) < len(classes):
                order = np.concatenate([chosen, discarded])
                _, first = np.unique(labels[order], return_index=True)
                keep = np.zeros(len(y), dtype=bool)
                keep[first] = True
                keep[np.flatnonzero(~keep)[:sample_size - len(classes)]] = True
                chosen = order[keep]
            return _safe_indexing(X, chosen), _safe_indexing(y, chosen)
        else:
            rng = np.random.RandomState(self.args.seed)
            idx = rng.choice(X.shape[0], size=sample_size, replace=False)
            from sklearn.utils import _safe_indexing
            X = _safe_indexing(X, idx)
            y = _safe_indexing(y, idx)
        return X, y


    def data_format(self, is_train = True, N = None, C = None, y = None):
        """
        Format the data for training or testing.

        :param is_train: bool, whether the data is for training or testing
        :param N: dict, numerical data
        :param C: dict, categorical data
        :param y: dict, labels
        """
        if is_train:
            self.N, self.C, self.num_new_value, self.imputer, self.cat_new_value = data_nan_process(self.N, self.C, self.args.num_nan_policy, self.args.cat_nan_policy)
            self.y, self.y_info, self.label_encoder = data_label_process(self.y, self.is_regression)
            self.N,self.num_encoder = num_enc_process(self.N,num_policy = self.args.num_policy, n_bins = self.args.config['training']['n_bins'],y_train=self.y['train'],is_regression=self.is_regression)
            self.N, self.C, self.ord_encoder, self.mode_values, self.cat_encoder = data_enc_process(self.N, self.C, self.args.cat_policy, self.y['train'])
            self.N, self.normalizer = data_norm_process(self.N, self.args.normalization, self.args.seed)
            
            if self.is_regression:
                self.d_out = 1
            else:
                self.d_out = self.y_info['n_classes']
            self.d_in = 0 if self.N is None else self.N['train'].shape[1]
            self.categories = get_categories(self.C)
            self.N, self.C, self.y, self.train_loader, self.val_loader, self.criterion = data_loader_process(self.is_regression, (self.N, self.C), self.y, self.y_info, self.args.device, self.args.batch_size, is_train = True,is_float=self.args.use_float)
        else:
            N_test, C_test, _, _, _ = data_nan_process(N, C, self.args.num_nan_policy, self.args.cat_nan_policy, self.num_new_value, self.imputer, self.cat_new_value)
            y_test, _, _ = data_label_process(y, self.is_regression, self.y_info, self.label_encoder)
            N_test,_ = num_enc_process(N_test,num_policy=self.args.num_policy,n_bins = self.args.config['training']['n_bins'],y_train=None,encoder = self.num_encoder)
            N_test, C_test, _, _, _ = data_enc_process(N_test, C_test, self.args.cat_policy, None, self.ord_encoder, self.mode_values, self.cat_encoder)
            N_test, _ = data_norm_process(N_test, self.args.normalization, self.args.seed, self.normalizer)
            _, _, _, self.test_loader, _ =  data_loader_process(self.is_regression, (N_test, C_test), y_test, self.y_info, self.args.device, self.args.batch_size, is_train = False,is_float=self.args.use_float)                      
            if N_test is not None and C_test is not None:
                self.N_test,self.C_test = N_test['test'],C_test['test']
            elif N_test is None and C_test is not None:
                self.N_test,self.C_test = None,C_test['test']
            else:
                self.N_test,self.C_test = N_test['test'],None
            self.y_test = y_test['test']
    
    
    def fit(self, data, info, train = True, config = None):
        """
        Fit the method to the data.

        :param data: tuple, (N, C, y)
        :param info: dict, information about the data
        :param train: bool, whether to train the method
        :param config: dict, configuration for the method
        """
        # if the method already fit the dataset, skip these steps (such as the hyper-tune process)
        N, C, y = data
        self.D = Dataset(N, C, y, info)
        self.N, self.C, self.y = self.D.N, self.D.C, self.D.y
        self.is_binclass, self.is_multiclass, self.is_regression = self.D.is_binclass, self.D.is_multiclass, self.D.is_regression
        self.n_num_features, self.n_cat_features = self.D.n_num_features, self.D.n_cat_features
        if config is not None:
            self.reset_stats_withconfig(config)
        self.data_format(is_train = True)
        self.construct_model()
        loader = self.train_loader
        if loader.batch_size and any(isinstance(m, torch.nn.BatchNorm1d) for m in self.model.modules()):
            sampler = _BatchNormSampler(loader.sampler, loader.batch_size, drop_last=False)
            if len(sampler) < len(loader):
                self.train_loader = torch.utils.data.DataLoader(loader.dataset, batch_sampler=sampler)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), 
            lr=self.args.config['training']['lr'], 
            weight_decay=self.args.config['training']['weight_decay']
        )
        # if not train, skip the training process. such as load the checkpoint and directly predict the results
        if not train:
            return

        time_cost = 0
        for epoch in range(self.args.max_epoch):
            tic = time.time()
            self.train_epoch(epoch)
            self.validate(epoch)
            elapsed = time.time() - tic
            time_cost += elapsed
            print(f'Epoch: {epoch}, Time cost: {elapsed}')
            if not self.continue_training:
                break
        torch.save(
            dict(params=self.model.state_dict()),
            osp.join(self.args.save_path, 'epoch-last-{}.pth'.format(str(self.args.seed)))
        )
        self.fit_time = time_cost


    def predict(self, data, info, model_name):
        """
        Predict the results of the data.

        :param data: tuple, (N, C, y)
        :param info: dict, information about the data
        :param model_name: str, name of the model
        :return: tuple, (loss, metric, metric_name, predictions)
        """
        N, C, y = data
        self.model.load_state_dict(torch.load(osp.join(self.args.save_path, model_name + '-{}.pth'.format(str(self.args.seed))))['params'])
        print('best epoch {}, best val res={:.4f}'.format(self.trlog['best_epoch'], self.trlog['best_res']))
        
        ## Evaluation Stage
        self.model.eval()
        self.data_format(False, N, C, y)
        
        tic = time.time()
        test_logit, test_label = [], []
        with torch.no_grad():
            for i, (X, y) in tqdm(enumerate(self.test_loader)):
                if self.N is not None and self.C is not None:
                    X_num, X_cat = X[0], X[1]
                elif self.C is not None and self.N is None:
                    X_num, X_cat = None, X
                else:
                    X_num, X_cat = X, None  
                        
                pred = self.model(X_num, X_cat)

                test_logit.append(pred)
                test_label.append(y)
        
        self.predict_time = time.time() - tic
        
        test_logit = torch.cat(test_logit, 0)
        test_label = torch.cat(test_label, 0)
        
        vl = self.criterion(test_logit, test_label).item()     
        vres, metric_name = self._native_metric(test_logit, test_label, self.y_info)

        # Denormalize regression predictions back to original scale for return value
        if self.is_regression and self.y_info.get('policy') == 'mean_std':
            test_logit = test_logit * self.y_info['std'] + self.y_info['mean']

        print('Test: loss={:.4f}'.format(vl))
        for name, res in zip(metric_name, vres):
            print('[{}]={:.4f}'.format(name, res))
        
        return vl, vres, metric_name, test_logit


    def train_epoch(self, epoch):
        """
        Train the model for one epoch.

        :param epoch: int, the current epoch
        """
        self.model.train()
        tl = Averager()
        for i, (X, y) in enumerate(self.train_loader, 1):
            self.train_step = self.train_step + 1
            if self.N is not None and self.C is not None:
                X_num, X_cat = X[0], X[1]
            elif self.C is not None and self.N is None:
                X_num, X_cat = None, X
            else:
                X_num, X_cat = X, None

            loss = self.criterion(self.model(X_num, X_cat), y)

            tl.add(loss.item())
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            if (i-1) % 50 == 0 or i == len(self.train_loader):
                print('epoch {}, train {}/{}, loss={:.4f} lr={:.4g}'.format(
                    epoch, i, len(self.train_loader), loss.item(), self.optimizer.param_groups[0]['lr']))
            del loss
        tl = tl.item()
        self.trlog['train_loss'].append(tl)    


    def validate(self, epoch):
        """
        Validate the model.

        :param epoch: int, the current epoch
        """
        print('best epoch {}, best val res={:.4f}'.format(
            self.trlog['best_epoch'], 
            self.trlog['best_res']))
        
        ## Evaluation Stage
        self.model.eval()
        test_logit, test_label = [], []
        with torch.no_grad():
            for i, (X, y) in tqdm(enumerate(self.val_loader)):
                if self.N is not None and self.C is not None:
                    X_num, X_cat = X[0], X[1]
                elif self.C is not None and self.N is None:
                    X_num, X_cat = None, X
                else:
                    X_num, X_cat = X, None                            

                pred = self.model(X_num, X_cat)

                test_logit.append(pred)
                test_label.append(y)
                
        test_logit = torch.cat(test_logit, 0)
        test_label = torch.cat(test_label, 0)
        
        vl = self.criterion(test_logit, test_label).item()   

        if self.is_regression:
            task_type = 'regression'
            measure = np.less_equal
        else:
            task_type = 'classification'
            measure = np.greater_equal

        vres, metric_name = self._native_metric(test_logit, test_label, self.y_info)

        print('epoch {}, val, loss={:.4f} {} result={:.4f}'.format(epoch, vl, task_type, vres[0]))
        from TALENT.model.lib.tuning_metric import select_objective
        _score, _higher = select_objective(vres, metric_name, self.args, self.is_regression)
        measure = np.greater_equal if _higher else np.less_equal
        if measure(_score, self.trlog['best_res']) or epoch == 0:
            self.trlog['best_res'] = _score
            self.trlog['best_epoch'] = epoch
            torch.save(
                dict(params=self.model.state_dict()),
                osp.join(self.args.save_path, 'best-val-{}.pth'.format(str(self.args.seed)))
            )
            self.val_count = 0
        else:
            self.val_count += 1
            if self.val_count > 20:
                self.continue_training = False
        torch.save(self.trlog, osp.join(self.args.save_path, 'trlog'))   


    def _native_metric(self, predictions, labels, y_info):
        """Score the adapter's raw outputs, even when logits happen to sum to one."""
        if not self.is_regression:
            from TALENT.model.lib.evaluation import standardize_predict_proba
            from TALENT.model.method_registry import METHOD_REGISTRY

            spec = METHOD_REGISTRY.get(getattr(self.args, "model_type", None))
            if spec is not None:
                probabilities = standardize_predict_proba(predictions, spec.output_type, False)
                if probabilities is not None:
                    predictions = probabilities
        return self.metric(predictions, labels, y_info)

    def metric(self, predictions, labels, y_info, threshold=None):
        """
        Compute the evaluation metric.

        :param predictions: Predictions to score. A classification probability
            matrix can be supplied directly. Adapters use ``_native_metric``
            to interpret raw scores according to their registered output type.
        :param labels: np.ndarray, labels
        :param y_info: dict, information about the labels
        :param threshold: float or None. If given **and** the task is binary
            classification, use ``predictions[:, 1] >= threshold`` for the
            hard-prediction metrics (Accuracy, Avg_Recall, Avg_Precision,
            F1). Threshold-independent metrics (LogLoss, AUC, Brier, ECE)
            are not affected. Silently ignored for regression/multiclass.
        :return: tuple, (metric, metric_name). For classification, the
            tuple includes Brier and ECE in addition to the existing
            metrics; they are appended at the end so positional access of
            existing fields is preserved.
        """
        if not isinstance(labels, np.ndarray):
            labels = labels.cpu().numpy()
        if not isinstance(predictions, np.ndarray):
            predictions = predictions.cpu().numpy()
        if self.is_regression:
            mae = skm.mean_absolute_error(labels, predictions)
            rmse = skm.mean_squared_error(labels, predictions) ** 0.5
            r2 = skm.r2_score(labels, predictions)
            if y_info['policy'] == 'mean_std':
                mae *= y_info['std']
                rmse *= y_info['std']
            return (mae, r2, rmse), ("MAE", "R2", "RMSE")
        elif self.is_binclass:
            predictions = check_softmax(predictions, model_type=getattr(self.args, "model_type", None))
            # Hard predictions: prefer the user-supplied threshold; else argmax.
            if threshold is not None:
                hard_preds = (predictions[:, 1] >= threshold).astype(int)
            else:
                hard_preds = predictions.argmax(axis=-1)
            accuracy = skm.accuracy_score(labels, hard_preds)
            avg_recall = skm.balanced_accuracy_score(labels, hard_preds)
            avg_precision = skm.precision_score(labels, hard_preds, average='macro', zero_division=0)
            f1_score = skm.f1_score(labels, hard_preds, average='binary')
            log_loss = skm.log_loss(labels, predictions, labels=y_info['classes'])
            auc = skm.roc_auc_score(labels, predictions[:, 1], labels=y_info['classes']) if len(np.unique(labels)) == 2 else float("nan")
            # Calibration metrics (threshold-independent).
            from TALENT.model.lib.calibration import brier_score, expected_calibration_error
            brier = brier_score(labels, predictions)
            ece = expected_calibration_error(labels, predictions)
            return (
                (accuracy, avg_recall, avg_precision, f1_score, log_loss, auc, brier, ece),
                ("Accuracy", "Avg_Recall", "Avg_Precision", "F1", "LogLoss", "AUC", "Brier", "ECE"),
            )
        elif self.is_multiclass:
            predictions = check_softmax(predictions, model_type=getattr(self.args, "model_type", None))
            hard_preds = predictions.argmax(axis=-1)
            accuracy = skm.accuracy_score(labels, hard_preds)
            avg_recall = skm.balanced_accuracy_score(labels, hard_preds)
            avg_precision = skm.precision_score(labels, hard_preds, average='macro', zero_division=0)
            f1_score = skm.f1_score(labels, hard_preds, average='macro')
            log_loss = skm.log_loss(labels, predictions, labels=y_info['classes'])

            present_classes = np.unique(labels)
            if len(present_classes) < 2:
                auc = float("nan")
            else:
                labels_bin = label_binarize(labels, classes=y_info['classes'])
                class_indices = [i for i, c in enumerate(y_info['classes']) if c in present_classes]
                preds_sliced = predictions[:, class_indices]
                labels_bin = labels_bin[:, class_indices]
                auc = skm.roc_auc_score(labels_bin, preds_sliced, labels=present_classes, average='macro', multi_class='ovr')

            # Calibration metrics (use full-class probability vector).
            from TALENT.model.lib.calibration import brier_score, expected_calibration_error
            brier = brier_score(labels, predictions)
            ece = expected_calibration_error(labels, predictions)

            return (
                (accuracy, avg_recall, avg_precision, f1_score, log_loss, auc, brier, ece),
                ("Accuracy", "Avg_Recall", "Avg_Precision", "F1", "LogLoss", "AUC", "Brier", "ECE"),
            )
        else:
            raise ValueError("Unknown tabular task type")

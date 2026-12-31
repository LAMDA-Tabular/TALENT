import warnings

import numpy as np
import torch
import torch.nn as nn
import pandas as pd
import category_encoders as ce
import sklearn

class GRANDE(nn.Module):
    _version = 2

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
        key = prefix + "features_by_estimator"
        if key not in state_dict and local_metadata.get("version", 1) < 2:
            warnings.warn(
                "Legacy GRANDE checkpoint has no feature indices. Reusing the current "
                "mapping requires the original initialization to reproduce predictions.",
                UserWarning, stacklevel=2,
            )
            state_dict[key] = self.features_by_estimator
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args)

    def __init__(self, *, batch_size, task_type, **args):
        super(GRANDE, self).__init__()
        self.set_params(**args)
        
        self.batch_size = batch_size
        self.task_type = task_type

        self.internal_node_num_ = 2 ** self.depth - 1
        self.leaf_node_num_ = 2 ** self.depth
        
    def forward(self, inputs):
        training = self.training

        subset = self.data_subset_fraction < 1.0 and training
        if subset:
            rows = self.data_select.T.to(inputs.device)
            X_estimator = inputs[rows.unsqueeze(-1), self.features_by_estimator.to(inputs.device)]
        else:
            X_estimator = inputs[:, self.features_by_estimator]

        split_index_array = self.entmax15(self.split_index_array)

        # Hard splits in the forward pass, soft gradients in the backward pass.
        hard_index = nn.functional.one_hot(
            split_index_array.argmax(dim=-1), num_classes=split_index_array.shape[-1]
        ).to(split_index_array)
        split_index_array = split_index_array + (hard_index - split_index_array).detach()
        X_estimator = X_estimator.to(split_index_array)

        s1_sum = torch.einsum("ein,ein->ei", self.split_values, split_index_array)
        s2_sum = torch.einsum("ben,ein->bei", X_estimator, split_index_array)

        node_result = (torch.nn.functional.softsign(s1_sum - s2_sum) + 1) / 2
        node_result_corrected = node_result + (node_result.round() - node_result).detach()

        node_result_extended = node_result_corrected[:, :, self.internal_node_index_list]
        
        
        
        self.path_identifier_list = self.path_identifier_list.to(node_result)
        p = torch.prod(((1 - self.path_identifier_list) * node_result_extended + self.path_identifier_list * (1 - node_result_extended)), dim=3)

        estimator_weights_leaf = torch.einsum("el,bel->be", self.estimator_weights, p)
        if subset:
            # Normalise across the estimators that sampled each original row.
            flat_rows = rows.reshape(-1)
            maxima = inputs.new_full((len(inputs),), -torch.inf, dtype=estimator_weights_leaf.dtype)
            maxima.scatter_reduce_(0, flat_rows, estimator_weights_leaf.detach().reshape(-1), reduce="amax")
            weights = (estimator_weights_leaf - maxima[rows]).exp()
            totals = weights.new_zeros(len(inputs)).scatter_add_(0, flat_rows, weights.reshape(-1))
            estimator_weights_leaf_softmax = weights / totals[rows]
        else:
            estimator_weights_leaf_softmax = torch.nn.functional.softmax(estimator_weights_leaf, dim=-1)

        if self.dropout > 0 and training:
            dropped = nn.functional.dropout(estimator_weights_leaf_softmax, p=self.dropout)
            if self.task_type != 'regression' and not self.from_logits:
                # A probability mixture needs unit mass even during dropout.
                if subset:
                    mass = dropped.new_zeros(len(inputs)).scatter_add_(0, flat_rows, dropped.reshape(-1))[rows]
                else:
                    mass = dropped.sum(dim=-1, keepdim=True)
                dropped = torch.where(mass > 0, dropped / mass.clamp_min(torch.finfo(dropped.dtype).tiny),
                                      estimator_weights_leaf_softmax)
            estimator_weights_leaf_softmax = dropped

        if self.task_type == 'regression':
            layer_output = torch.einsum('el,bel->be', self.leaf_classes_array, p)
            layer_output = torch.einsum('be,be->be', estimator_weights_leaf_softmax, layer_output)
        elif self.task_type == 'binclass':
            if self.from_logits:
                layer_output = torch.einsum('el,bel->be', self.leaf_classes_array, p)
            else:
                layer_output = torch.sigmoid(torch.einsum('el,bel->be', self.leaf_classes_array, p))
            layer_output = torch.einsum('be,be->be', estimator_weights_leaf_softmax, layer_output)
        elif self.task_type == 'multiclass':
            if self.from_logits:
                layer_output = torch.einsum('elc,bel->bec', self.leaf_classes_array, p)
                layer_output = torch.einsum('be,bec->bec', estimator_weights_leaf_softmax, layer_output)
            else:
                layer_output = torch.nn.functional.softmax(torch.einsum('elc,bel->bec', self.leaf_classes_array, p), dim=-1)
                layer_output = torch.einsum('be,bec->bec', estimator_weights_leaf_softmax, layer_output)

        if subset:
            result = layer_output.new_zeros(len(inputs)).scatter_add_(0, flat_rows, layer_output.reshape(-1))
        else:
            if self.task_type == 'regression' or self.task_type == 'binclass':
                result = torch.einsum('be->b', layer_output)
            else:
                result = torch.einsum('bec->bc', layer_output)

        if self.task_type == 'regression' or self.task_type == 'binclass':
            result = result.unsqueeze(1)
        return result

    def build_model(self):
        if self.selected_variables > 1:
            self.selected_variables = min(self.selected_variables, self.number_of_variables)
        else:
            self.selected_variables = int(self.number_of_variables * self.selected_variables)
            self.selected_variables = min(self.selected_variables, 50)
            self.selected_variables = max(self.selected_variables, 10)
            self.selected_variables = min(self.selected_variables, self.number_of_variables)  
        if self.task_type != 'binclass':
            self.data_subset_fraction = 1.0
        if self.data_subset_fraction < 1.0:
            self.subset_size = max(1, int(self.batch_size * self.data_subset_fraction))
            if self.bootstrap:
                self.data_select = torch.randint(0, self.batch_size, (self.n_estimators, self.subset_size))
            else:
                indices = [np.random.choice(self.batch_size, size=self.subset_size, replace=False) for _ in range(self.n_estimators)]
                self.data_select = torch.tensor(indices)

        # Feature choices are part of the learned splits at inference time.
        features = np.stack([
            np.random.choice(self.number_of_variables, size=self.selected_variables, replace=False)
            for _ in range(self.n_estimators)
        ])
        self.register_buffer("features_by_estimator", torch.as_tensor(features, dtype=torch.long))

        self.path_identifier_list = []
        self.internal_node_index_list = []
        for leaf_index in range(self.leaf_node_num_):
            for current_depth in range(1, self.depth + 1):
                path_identifier = (leaf_index // (2 ** (self.depth - current_depth))) % 2
                internal_node_index = 2 ** (current_depth - 1) + leaf_index // (2 ** (self.depth - current_depth + 1)) - 1
                self.path_identifier_list.append(path_identifier)
                self.internal_node_index_list.append(internal_node_index)
        self.path_identifier_list = torch.tensor(self.path_identifier_list).view(-1, self.depth).double()
        self.internal_node_index_list = torch.tensor(self.internal_node_index_list).view(-1, self.depth).long()

        leaf_classes_array_shape = [self.n_estimators, self.leaf_node_num_] if self.task_type in ['binclass', 'regression'] else [self.n_estimators, self.leaf_node_num_, self.number_of_classes]
        weight_shape = [self.n_estimators, self.leaf_node_num_]

        self.estimator_weights = nn.Parameter(torch.randn(weight_shape))
        self.split_values = nn.Parameter(torch.randn([self.n_estimators, self.internal_node_num_, self.selected_variables]))
        self.split_index_array = nn.Parameter(torch.randn([self.n_estimators, self.internal_node_num_, self.selected_variables]))
        self.leaf_classes_array = nn.Parameter(torch.randn(leaf_classes_array_shape))

    def entmax15(self, inputs, axis=-1):
        def _entmax_inner(inputs):
            inputs = inputs / 2
            inputs -= torch.max(inputs, dim=axis, keepdim=True)[0]
            threshold, _ = self.entmax_threshold_and_support(inputs, axis)
            outputs_sqrt = torch.relu(inputs - threshold)
            outputs = outputs_sqrt ** 2
            return outputs

        return _entmax_inner(inputs)

    def entmax_threshold_and_support(self, inputs, axis=-1):
        num_outcomes = inputs.shape[axis]
        inputs_sorted, _ = torch.sort(inputs, dim=axis, descending=True)
        rho = torch.arange(1, num_outcomes + 1, device=inputs.device, dtype=inputs.dtype)
        mean = torch.cumsum(inputs_sorted, dim=axis) / rho
        mean_sq = torch.cumsum(inputs_sorted ** 2, dim=axis) / rho
        delta = (1 - rho * (mean_sq - mean ** 2)) / rho
        delta_nz = torch.relu(delta)
        tau = mean - torch.sqrt(delta_nz)
        support_size = torch.sum(tau <= inputs_sorted, dim=axis, keepdim=True)
        tau_star = tau.gather(axis, support_size - 1)
        return tau_star, support_size

    def set_params(self, **kwargs):
        self.config = {}
        self.config.update(kwargs)

        if self.config['n_estimators'] == 1:
            self.config['selected_variables'] = 1.0
            self.config['data_subset_fraction'] = 1.0
            self.config['dropout'] = 0.0
            self.config['bootstrap'] = False
        
        for arg_key, arg_value in self.config.items():
            setattr(self, arg_key, arg_value)

    def preprocess_data(self, X_train, y_train, X_val, y_val):
        if isinstance(y_train, pd.Series):
            y_train = y_train.values.astype(np.float64)
        if isinstance(y_val, pd.Series):
            y_val = y_val.values.astype(np.float64)

        if not isinstance(X_train, pd.DataFrame):
            X_train = pd.DataFrame(X_train)
        if not isinstance(X_val, pd.DataFrame):
            X_val = pd.DataFrame(X_val)

        binary_indices = []
        low_cardinality_indices = []
        high_cardinality_indices = []
        num_columns = []
        for column_index, column in enumerate(X_train.columns):
            if column_index in self.cat_idx:
                if len(X_train.iloc[:, column_index].unique()) <= 2:
                    binary_indices.append(column)
                if len(X_train.iloc[:, column_index].unique()) < 5:
                    low_cardinality_indices.append(column)
                else:
                    high_cardinality_indices.append(column)
            else:
                num_columns.append(column)

        cat_columns = [col for col in X_train.columns if col not in num_columns]

        if len(num_columns) > 0:
            self.mean_train_num = X_train[num_columns].mean(axis=0)
            X_train[num_columns] = X_train[num_columns].fillna(self.mean_train_num)
            X_val[num_columns] = X_val[num_columns].fillna(self.mean_train_num)
        if len(cat_columns) > 0:
            self.mode_train_cat = X_train[cat_columns].mode(axis=0).iloc[0]
            X_train[cat_columns] = X_train[cat_columns].fillna(self.mode_train_cat)
            X_val[cat_columns] = X_val[cat_columns].fillna(self.mode_train_cat)

        self.cat_columns = cat_columns
        self.num_columns = num_columns

        self.encoder_ordinal = ce.OrdinalEncoder(cols=binary_indices)
        self.encoder_ordinal.fit(X_train)
        X_train = self.encoder_ordinal.transform(X_train)
        X_val = self.encoder_ordinal.transform(X_val)

        self.encoder_loo = ce.LeaveOneOutEncoder(cols=high_cardinality_indices)
        X_train = self.encoder_loo.fit_transform(X_train, y_train)
        X_val = self.encoder_loo.transform(X_val)

        self.encoder_ohe = ce.OneHotEncoder(cols=low_cardinality_indices)
        self.encoder_ohe.fit(X_train)
        X_train = self.encoder_ohe.transform(X_train)
        X_val = self.encoder_ohe.transform(X_val)

        X_train = X_train.astype(np.float64)
        X_val = X_val.astype(np.float64)
        X_train = X_train.values
        X_val = X_val.values
        

        return X_train, y_train, X_val, y_val

    def apply_preprocessing(self, X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        if len(self.num_columns) > 0:
            X[self.num_columns] = X[self.num_columns].fillna(self.mean_train_num)
        if len(self.cat_columns) > 0:
            X[self.cat_columns] = X[self.cat_columns].fillna(self.mode_train_cat)

        X = self.encoder_ordinal.transform(X)
        X = self.encoder_loo.transform(X)
        X = self.encoder_ohe.transform(X)

        return X.values.astype(np.float64)

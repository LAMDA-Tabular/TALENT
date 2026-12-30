import numpy as np
import sklearn
import torch
from torch.utils.data import Dataset
import typing as ty
ArrayDict = ty.Dict[str, np.ndarray]
def prepare_meta_feature(X, Y, args, *, return_indices=False):
    X_train, Y_train =  X['train'], Y['train']
    indices = []
    for label in np.unique(Y_train):
        rows = np.flatnonzero(Y_train == label)
        indices.append(sklearn.utils.resample(
            rows, replace=False, n_samples=min(args.centers_num, len(rows)), random_state=args.seed,
        ))
    centers = [X_train[ids] for ids in indices]
    return (centers, indices) if return_indices else centers

def prepare_meta_feature_regression(X, Y, args, dataname=None, is_meta=False, *, return_indices=False):
    X_train, Y_train =  X['train'], Y['train']
    XY_train = np.concatenate((X_train, Y_train.reshape(-1,1)), axis=1)
    indices = sklearn.utils.resample(
        np.arange(len(X_train)), replace=False,
        n_samples=min(args.centers_num, len(X_train)), random_state=args.seed,
    )
    centers = XY_train[indices]
    return (centers, indices) if return_indices else centers

def to_tensors(data: ArrayDict) -> ty.Dict[str, torch.Tensor]:
    return {k: torch.as_tensor(v) for k, v in data.items()}

class TabPTMData(Dataset):

    def __init__(self, dataset, X, Y, y_info, part, *, return_index=False):
        assert(part in ['train', 'val', 'test'])
        self.X_num = X[part]
        self.return_index = return_index
        self.Y, self.y_info = Y[part], y_info

        self.dataset = dataset        
        if dataset.is_regression:
            self.num_class = 1
        elif 'train' in Y:
            self.num_class = torch.unique(Y['train']).shape[0]
        else:
            self.num_class = y_info['n_classes']
        self.is_regression = dataset.is_regression

    def get_dim_in(self):
        return 0 if self.X_num is None else self.X_num.shape[1]

    def get_categories(self):
        return (
            None
        )

    def __len__(self):
        return len(self.Y)
    
    def __getitem__(self, i):
        data, label = self.X_num[i], self.Y[i]

        return (data, label, i) if self.return_index else (data, label)

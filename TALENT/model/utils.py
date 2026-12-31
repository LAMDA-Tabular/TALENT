from copy import deepcopy
from math import isfinite
from numbers import Integral, Real
from pathlib import Path
import os
import shutil
import time
import errno
import pprint
import torch
import numpy as np
import random
import json
import os.path as osp

THIS_PATH = os.path.dirname(__file__)


def check_softmax(logits, *, model_type=None):
    """
    Convert classification scores to a probability matrix for metric calculation.

    :param logits: An (N, C) matrix, or one score per row for a binary task.
        A matrix of probabilities may also be supplied directly.
    :param model_type: Optional method ID used to interpret a binary vector
        and to normalise outputs from probability-based methods.
    :return: np.ndarray of shape (N, C) with probabilities
    """
    from TALENT.model.lib.evaluation import standardize_predict_proba
    from TALENT.model.method_registry import METHOD_REGISTRY, OutputType

    spec = METHOD_REGISTRY.get(model_type)
    if spec is not None and spec.output_type == OutputType.PROBABILITIES:
        return standardize_predict_proba(logits, spec.output_type, is_regression=False)
    if logits.ndim == 1 or (logits.ndim == 2 and logits.shape[1] == 1):
        return standardize_predict_proba(logits, OutputType.LOGITS, is_regression=False)

    # Use at least FP32 for softmax, retaining the input precision when
    # deciding whether the caller already supplied probabilities.
    half_precision = logits.dtype == np.float16
    if half_precision:
        logits = logits.astype(np.float32)
    tolerance = np.finfo(np.float16).eps if half_precision else 1e-5
    if np.any((logits < 0) | (logits > 1)) or not np.allclose(logits.sum(axis=-1), 1, atol=tolerance):
        exps = np.exp(logits - np.max(logits, axis=1, keepdims=True))  # stabilize by subtracting max
        return exps / np.sum(exps, axis=1, keepdims=True)
    if half_precision:
        return standardize_predict_proba(logits, OutputType.PROBABILITIES, is_regression=False)
    return logits


def probability_nll(probabilities, labels):
    """
    Mean negative log-likelihood of ``labels`` under predicted class probabilities.

    Use this as the reported loss for methods whose ``predict`` returns
    probabilities: ``F.cross_entropy`` expects logits and would apply a second
    softmax on top of the probabilities.

    :param probabilities: An (N, K) probability matrix or, for binary
        classification, one positive-class probability per row.
    :param labels: (N,) integer class labels
    :return: float
    """
    if hasattr(probabilities, 'detach'):
        probabilities = probabilities.detach().cpu().numpy()
    p = torch.as_tensor(np.asarray(probabilities, dtype=np.float64))
    if p.ndim == 1 or (p.ndim == 2 and p.shape[1] == 1):
        positive = p.reshape(-1)
        p = torch.stack((1 - positive, positive), dim=1)
    y = torch.as_tensor(labels, dtype=torch.long, device="cpu").reshape(-1)
    return torch.nn.functional.nll_loss(torch.log(p.clamp_min(1e-12)), y).item()


def mkdir(path):
    """
    Create a directory if it does not exist.

    :path: str, path to the directory
    """
    try:
        os.makedirs(path)
    except OSError as exc:  # Python >2.5
        if exc.errno == errno.EEXIST and os.path.isdir(path):
            pass
        else:
            raise


def set_gpu(x):
    """
    Set environment variable CUDA_VISIBLE_DEVICES
    
    :x: str, GPU id
    """
    os.environ['CUDA_VISIBLE_DEVICES'] = x
    print('using gpu:', x)


def ensure_path(path, remove=True):
    """
    Ensure a path exists.

    path: str, path to the directory
    remove: bool, whether to remove the directory if it exists
    """
    if os.path.exists(path):
        if remove:
            if input('{} exists, remove? ([y]/n)'.format(path)) != 'n':
                shutil.rmtree(path)
                os.mkdir(path)
    else:
        os.mkdir(path)


#  --- criteria helper ---
class Averager():
    """
    A simple averager.

    """

    def __init__(self):
        self.n = 0
        self.v = 0

    def add(self, x):
        """
        
        :x: float, value to be added
        """
        self.v = (self.v * self.n + x) / (self.n + 1)
        self.n += 1

    def item(self):
        return self.v


class Timer():

    def __init__(self):
        self.o = time.time()

    def measure(self, p=1):
        """
        Measure the time since the last call to measure.

        :p: int, period of printing the time
        """

        x = (time.time() - self.o) / p
        x = int(x)
        if x >= 3600:
            return '{:.1f}h'.format(x / 3600)
        if x >= 60:
            return '{}m'.format(round(x / 60))
        return '{}s'.format(x)


_utils_pp = pprint.PrettyPrinter()


def pprint(x):
    _utils_pp.pprint(x)


#  ---- import from lib.util -----------
def set_seeds(base_seed: int, one_cuda_seed: bool = False) -> None:
    """
    Set random seeds for reproducibility.

    :base_seed: int, base seed
    :one_cuda_seed: bool, whether to set one seed for all GPUs
    """
    assert 0 <= base_seed < 2 ** 32 - 10000
    random.seed(base_seed)
    np.random.seed(base_seed + 1)
    torch.manual_seed(base_seed + 2)
    cuda_seed = base_seed + 3
    if one_cuda_seed:
        torch.cuda.manual_seed_all(cuda_seed)
    elif torch.cuda.is_available():
        # the following check should never succeed since torch.manual_seed also calls
        # torch.cuda.manual_seed_all() inside; but let's keep it just in case
        if not torch.cuda.is_initialized():
            torch.cuda.init()
        # Source: https://github.com/pytorch/pytorch/blob/2f68878a055d7f1064dded1afac05bb2cb11548f/torch/cuda/random.py#L109
        for i in range(torch.cuda.device_count()):
            default_generator = torch.cuda.default_generators[i]
            default_generator.manual_seed(cuda_seed + i)


def get_device(device=None, *, gpu=None) -> torch.device:
    """Resolve a Python API device within the GPUs already visible to this process."""
    if device is not None:
        return torch.device(device)
    if gpu in ('cpu', '') or not torch.cuda.is_available():
        return torch.device('cpu')
    index = int(gpu) if str(gpu).isdecimal() else 0
    return torch.device('cuda', index)


import sklearn.metrics as skm


def rmse(y, prediction, y_info):
    """
    
    :y: np.ndarray, ground truth
    :prediction: np.ndarray, prediction
    :y_info: dict, information about the target variable
    :return: float, root mean squared error
    """
    rmse = skm.mean_squared_error(y, prediction) ** 0.5  # type: ignore[code]
    if y_info['policy'] == 'mean_std':
        rmse *= y_info['std']
    return rmse


def load_config(args, config=None, config_name=None):
    """
    Load the config file.

    :args: argparse.Namespace, arguments
    :config: dict, config file
    :config_name: str, name of the config file
    :return: argparse.Namespace, arguments
    """
    if config is None:
        config_path = os.path.join(os.path.abspath(os.path.join(THIS_PATH, '..')),
                                   'configs', args.dataset,
                                   '{}.json'.format(args.model_type if args.config_name is None else args.config_name))
        with open(config_path, 'r') as fp:
            config = json.load(fp)

    # set additional parameters
    args.config = config

    # save the config files
    with open(os.path.join(args.save_path,
                           '{}.json'.format('config' if config_name is None else config_name)), 'w') as fp:
        args_dict = {key: value for key, value in vars(args).items() if key != 'device'}
        json.dump(args_dict, fp, sort_keys=True, indent=4)

    return args


# parameter search
def sample_parameters(trial, space, base_config):
    """
    Sample hyper-parameters.

    :trial: optuna.trial.Trial, trial
    :space: dict, search space
    :base_config: dict, base configuration
    :return: dict, sampled hyper-parameters
    """

    def suggest(distribution, label, *args):
        if distribution == "uniform":
            return trial.suggest_float(label, *args)
        if distribution == "loguniform":
            return trial.suggest_float(label, *args, log=True)
        if distribution == "discrete_uniform":
            low, high, step = args
            return trial.suggest_float(label, low, high, step=step)
        return getattr(trial, f'suggest_{distribution}')(label, *args)

    result = {}
    for label, subspace in space.items():
        if isinstance(subspace, dict):
            result[label] = sample_parameters(trial, subspace, base_config)
        else:
            assert isinstance(subspace, list)
            distribution, *args = subspace

            if distribution.startswith('?'):
                default_value = args[0]
                result[label] = (
                    suggest(distribution.lstrip('?'), label, *args[1:])
                    if trial.suggest_categorical(f'optional_{label}', [False, True])
                    else default_value
                )

            elif distribution == '$logreg_C':
                # Reserve one trial for the unpenalized model. C has no
                # effect there. A one-trial search still tests an L2 model.
                if trial.number == 1:
                    result["penalty"] = None
                else:
                    result[label] = suggest("loguniform", label, *args)

            elif distribution == '$mlp_d_layers':
                min_n_layers, max_n_layers, d_min, d_max = args
                n_layers = trial.suggest_int('n_layers', min_n_layers, max_n_layers)
                suggest_dim = lambda name: trial.suggest_int(name, d_min, d_max)  # noqa
                d_first = [suggest_dim('d_first')] if n_layers else []
                d_middle = (
                    [suggest_dim('d_middle')] * (n_layers - 2) if n_layers > 2 else []
                )
                d_last = [suggest_dim('d_last')] if n_layers > 1 else []
                result[label] = d_first + d_middle + d_last

            elif distribution == '$d_token':
                assert len(args) == 2
                try:
                    n_heads = base_config['model']['n_heads']
                except KeyError:
                    n_heads = base_config['model']['n_latent_heads']

                for x in args:
                    assert x % n_heads == 0
                result[label] = trial.suggest_int('d_token', *args, step=n_heads)

            elif distribution in ['$d_ffn_factor', '$d_hidden_factor']:
                if base_config['model']['activation'].endswith('glu'):
                    args = (args[0] * 2 / 3, args[1] * 2 / 3)
                result[label] = trial.suggest_float(label, *args)

            else:
                result[label] = suggest(distribution, label, *args)
    return result


def merge_sampled_parameters(config, sampled_parameters):
    """
    Merge the sampled hyper-parameters.

    :config: dict, configuration
    :sampled_parameters: dict, sampled hyper-parameters
    """
    for k, v in sampled_parameters.items():
        if isinstance(v, dict):
            merge_sampled_parameters(config.setdefault(k, {}), v)
        else:
            # If there are parameters in the default config, the value of the parameter will be overwritten.
            config[k] = v


def _apply_cli_preprocessing_defaults(args, defaults):
    """Choose valid defaults for the selected method and validate explicit CLI flags."""
    from TALENT.model.method_registry import get_method_spec

    spec = get_method_spec(args.model_type)
    if args.cat_policy is None:
        args.cat_policy = defaults['cat_policy']
        if spec.cat_policy is not None and args.cat_policy not in spec.cat_policy:
            args.cat_policy = spec.cat_policy[0]
    if args.normalization is None:
        args.normalization = spec.normalization or defaults['normalization']
    if args.num_policy is None:
        args.num_policy = spec.num_policy or defaults['num_policy']
    spec.validate_args(args)


def get_classical_args():
    """
    Get the arguments for classical models.

    :return: argparse.Namespace, arguments
    """

    import argparse
    import warnings
    import importlib.resources as pkg_resources
    import TALENT
    warnings.filterwarnings("ignore")
    with pkg_resources.files(TALENT).joinpath("configs/classical_configs.json").open("r") as f:
        default_args = json.load(f)

    parser = argparse.ArgumentParser()
    # basic parameters
    parser.add_argument('--dataset', type=str, default=default_args['dataset'])
    from TALENT.model.method_registry import classical_method_names
    parser.add_argument('--model_type', type=str,
                        default=default_args['model_type'],
                        choices=classical_method_names())

    # optimization parameters 
    parser.add_argument('--normalization', type=str,
                        choices=['none', 'standard', 'minmax', 'quantile', 'maxabs', 'power', 'robust'])
    parser.add_argument('--num_nan_policy', type=str, default=default_args['num_nan_policy'],
                        choices=['mean', 'median'])
    parser.add_argument('--cat_nan_policy', type=str, default=default_args['cat_nan_policy'],
                        choices=['new', 'most_frequent'])
    parser.add_argument('--cat_policy', type=str,
                        choices=['indices', 'ordinal', 'ohe', 'binary', 'hash', 'loo', 'target', 'catboost'])
    parser.add_argument('--num_policy', type=str,
                        choices=['none', 'Q_PLE', 'T_PLE', 'Q_Unary', 'T_Unary', 'Q_bins', 'T_bins', 'Q_Johnson',
                                 'T_Johnson'])
    parser.add_argument('--n_bins', type=int, default=default_args['n_bins'])
    parser.add_argument('--cat_min_frequency', type=float, default=default_args['cat_min_frequency'])

    # other choices
    parser.add_argument('--n_trials', type=int, default=default_args['n_trials'])
    parser.add_argument('--hpo_timeout', type=float, default=None,
                        help='Optional Optuna time budget in seconds per search.')
    parser.add_argument('--tune_metric', type=str, default=None,
                        help="HPO objective metric (e.g. AUC, R2, RMSE, LogLoss). "
                             "None keeps the legacy default (Accuracy / MAE-RMSE).")
    parser.add_argument('--seed_num', type=int, default=default_args['seed_num'])
    parser.add_argument('--gpu', default=default_args['gpu'])
    parser.add_argument('--tune', action='store_true', default=default_args['tune'])
    parser.add_argument('--tune_threshold', action='store_true',
                        help='Tune a binary decision threshold on validation F1 (default: use argmax)')
    parser.add_argument('--retune', action='store_true', default=default_args['retune'])
    parser.add_argument('--dataset_path', type=str, default=default_args['dataset_path'])
    parser.add_argument('--model_path', type=str, default=default_args['model_path'])
    parser.add_argument('--evaluate_option', type=str, default=default_args['evaluate_option'])
    args = parser.parse_args()
    if args.seed_num < 1:
        parser.error("--seed_num must be a positive integer")
    _apply_cli_preprocessing_defaults(args, default_args)

    set_gpu(args.gpu)
    save_path1 = '-'.join([args.dataset, args.model_type])

    save_path2 = 'Norm-{}'.format(args.normalization)
    save_path2 += '-Nan-{}-{}'.format(args.num_nan_policy, args.cat_nan_policy)
    save_path2 += '-Cat-{}'.format(args.cat_policy)

    if args.cat_min_frequency > 0.0:
        save_path2 += '-CatFreq-{}'.format(args.cat_min_frequency)
    if args.tune:
        save_path1 += '-Tune'

    save_path = osp.join(save_path1, save_path2)
    args.save_path = osp.join(args.model_path, save_path)
    mkdir(args.save_path)

    # load config parameters
    args.seed = 0

    with pkg_resources.files(TALENT).joinpath("configs/default", args.model_type + '.json').open("r") as f:
        default_para = json.load(f)

    with pkg_resources.files(TALENT).joinpath("configs/opt_space", args.model_type + '.json').open("r") as f:
        opt_space = json.load(f)

    args.config = default_para[args.model_type]
    set_seeds(args.seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    pprint(vars(args))

    args.config['fit']['n_bins'] = args.n_bins
    return args, default_para, opt_space


def get_deep_args():
    """
    Get the arguments for deep learning models.

    :return: argparse.Namespace, arguments
    """
    import argparse
    import warnings
    warnings.filterwarnings("ignore")

    parser = argparse.ArgumentParser()

    import importlib.resources as pkg_resources
    import TALENT
    warnings.filterwarnings("ignore")
    with pkg_resources.files(TALENT).joinpath("configs/deep_configs.json").open("r") as f:
        default_args = json.load(f)
    parser.add_argument('--dataset', type=str, default=default_args['dataset'])
    from TALENT.model.method_registry import deep_method_names
    parser.add_argument('--model_type', type=str, default=default_args['model_type'],
                        choices=deep_method_names())

    # optimization parameters
    parser.add_argument('--max_epoch', type=int, default=default_args['max_epoch'])
    parser.add_argument('--batch_size', type=int, default=default_args['batch_size'])
    parser.add_argument('--normalization', type=str,
                        choices=['none', 'standard', 'minmax', 'quantile', 'maxabs', 'power', 'robust', 'MncaPFN'])
    parser.add_argument('--num_nan_policy', type=str, default=default_args['num_nan_policy'],
                        choices=['mean', 'median'])
    parser.add_argument('--cat_nan_policy', type=str, default=default_args['cat_nan_policy'],
                        choices=['new', 'most_frequent'])
    parser.add_argument('--cat_policy', type=str,
                        choices=['indices', 'ordinal', 'ohe', 'binary', 'hash', 'loo', 'target', 'catboost',
                                 'tabr_ohe'])
    parser.add_argument('--num_policy', type=str,
                        choices=['none', 'Q_PLE', 'T_PLE', 'Q_Unary', 'T_Unary', 'Q_bins', 'T_bins', 'Q_Johnson',
                                 'T_Johnson'])
    parser.add_argument('--n_bins', type=int, default=default_args['n_bins'])
    parser.add_argument('--cat_min_frequency', type=float, default=default_args['cat_min_frequency'])

    # other choices
    parser.add_argument('--n_trials', type=int, default=default_args['n_trials'])
    parser.add_argument('--hpo_timeout', type=float, default=None,
                        help='Optional Optuna time budget in seconds per search.')
    parser.add_argument('--tune_metric', type=str, default=None,
                        help="HPO objective metric (e.g. AUC, R2, RMSE, LogLoss). "
                             "None keeps the legacy default (Accuracy / MAE-RMSE).")
    parser.add_argument('--seed_num', type=int, default=default_args['seed_num'])
    parser.add_argument('--workers', type=int, default=default_args['workers'])
    parser.add_argument('--gpu', default=default_args['gpu'])
    parser.add_argument('--tune', action='store_true', default=default_args['tune'])
    parser.add_argument('--tune_threshold', action='store_true',
                        help='Tune a binary decision threshold on validation F1 (default: use argmax)')

    parser.add_argument('--retune', action='store_true', default=default_args['retune'])
    parser.add_argument('--evaluate_option', type=str, default=default_args['evaluate_option'])
    parser.add_argument('--dataset_path', type=str, default=default_args['dataset_path'])
    parser.add_argument('--model_path', type=str, default=default_args['model_path'])
    parser.add_argument('--use_float', action='store_true', default=False,
                        help='Use float32 instead of float64 for model and data (default: False)')
    args = parser.parse_args()
    if args.seed_num < 1:
        parser.error("--seed_num must be a positive integer")
    _apply_cli_preprocessing_defaults(args, default_args)

    set_gpu(args.gpu)
    save_path1 = '-'.join([args.dataset, args.model_type])
    save_path2 = 'Epoch{}BZ{}'.format(args.max_epoch, args.batch_size)
    save_path2 += '-Norm-{}'.format(args.normalization)
    save_path2 += '-Nan-{}-{}'.format(args.num_nan_policy, args.cat_nan_policy)
    save_path2 += '-Cat-{}'.format(args.cat_policy)

    if args.cat_min_frequency > 0.0:
        save_path2 += '-CatFreq-{}'.format(args.cat_min_frequency)
    if args.tune:
        save_path1 += '-Tune'

    save_path = osp.join(save_path1, save_path2)
    args.save_path = osp.join(args.model_path, save_path)
    mkdir(args.save_path)

    # load config parameters
    with pkg_resources.files(TALENT).joinpath("configs/default", args.model_type + '.json').open("r") as f:
        default_para = json.load(f)

    with pkg_resources.files(TALENT).joinpath("configs/opt_space", args.model_type + '.json').open("r") as f:
        opt_space = json.load(f)
    args.config = default_para[args.model_type]

    args.seed = 0
    set_seeds(args.seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    pprint(vars(args))

    args.config['training']['n_bins'] = args.n_bins
    return args, default_para, opt_space


def show_results_classical(args, info, metric_name, results_list, time_list):
    """
    Show the results for classical models.

    :args: argparse.Namespace, arguments
    :info: dict, information about the dataset
    :metric_name: list, names of the metrics
    :results_list: list, list of results
    :time_list: list, list of time
    """
    metric_arrays = {name: [] for name in metric_name}

    for result in results_list:
        for idx, name in enumerate(metric_name):
            metric_arrays[name].append(result[idx])

    if len(time_list) and isinstance(time_list[0], tuple):
        fit_times, predict_times = zip(*time_list)
        metric_arrays.update(Time=fit_times, Fit_Time=fit_times, Inference_Time=predict_times)
        metric_name = metric_name + ('Time', 'Fit_Time', 'Inference_Time')
    else:
        metric_arrays['Time'] = time_list
        metric_name = metric_name + ('Time',)

    mean_metrics = {name: np.mean(metric_arrays[name]) for name in metric_name}
    std_metrics = {name: np.std(metric_arrays[name]) for name in metric_name}

    # Printing results
    print(f'{args.model_type}: {args.seed_num} Trials')
    hpo_time = getattr(args, "hpo_time", None) if getattr(args, "tune", False) else 0.0
    if hpo_time is not None:
        print(f"HPO_Time = {hpo_time:.8f} s")
    for name in metric_name:
        if info['task_type'] == 'regression' and name != 'Time':
            formatted_results = ', '.join(['{:.8e}'.format(e) for e in metric_arrays[name]])
            print(f'{name} Results: {formatted_results}')
            print(f'{name} MEAN = {mean_metrics[name]:.8e} ± {std_metrics[name]:.8e}')
        else:
            formatted_results = ', '.join(['{:.8f}'.format(e) for e in metric_arrays[name]])
            print(f'{name} Results: {formatted_results}')
            print(f'{name} MEAN = {mean_metrics[name]:.8f} ± {std_metrics[name]:.8f}')

    print('-' * 20, 'GPU info', '-' * 20)
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        print(f"{num_gpus} GPU Available.")
        for i in range(num_gpus):
            gpu_info = torch.cuda.get_device_properties(i)
            print(f"GPU {i}: {gpu_info.name}")
            print(f"  Total Memory:          {gpu_info.total_memory / 1024 ** 2} MB")
            print(f"  Multi Processor Count: {gpu_info.multi_processor_count}")
            print(f"  Compute Capability:    {gpu_info.major}.{gpu_info.minor}")
    else:
        print("CUDA is unavailable.")
    print('-' * 50)


def show_results(args, info, metric_name, loss_list, results_list, time_list):
    """
    Show the results for deep learning models.

    :args: argparse.Namespace, arguments
    :info: dict, information about the dataset
    :metric_name: list, names of the metrics
    :loss_list: list, list of loss
    :results_list: list, list of results
    :time_list: list, list of time
    """
    metric_arrays = {name: [] for name in metric_name}

    for result in results_list:
        for idx, name in enumerate(metric_name):
            metric_arrays[name].append(result[idx])

    fit_times, predict_times = zip(*time_list)
    total_times = [f + p for f, p in time_list]
    metric_arrays['Fit_Time'] = fit_times
    metric_arrays['Inference_Time'] = predict_times
    metric_arrays['Total_Time'] = total_times
    metric_name = metric_name + ('Fit_Time', 'Inference_Time', 'Total_Time')

    mean_metrics = {name: np.mean(metric_arrays[name]) for name in metric_name}
    std_metrics = {name: np.std(metric_arrays[name]) for name in metric_name}
    mean_loss = np.mean(np.array(loss_list))

    # Printing results
    print(f'{args.model_type}: {args.seed_num} Trials')
    hpo_time = getattr(args, "hpo_time", None) if getattr(args, "tune", False) else 0.0
    if hpo_time is not None:
        print(f"HPO_Time = {hpo_time:.8f} s")
    for name in metric_name:
        if info['task_type'] == 'regression' and not name.endswith('Time'):
            formatted_results = ', '.join(['{:.8e}'.format(e) for e in metric_arrays[name]])
            print(f'{name} Results: {formatted_results}')
            print(f'{name} MEAN = {mean_metrics[name]:.8e} ± {std_metrics[name]:.8e}')
        else:
            formatted_results = ', '.join(['{:.8f}'.format(e) for e in metric_arrays[name]])
            print(f'{name} Results: {formatted_results}')
            print(f'{name} MEAN = {mean_metrics[name]:.8f} ± {std_metrics[name]:.8f}')

    print(f'Mean Loss: {mean_loss:.8e}')

    print('-' * 20, 'GPU info', '-' * 20)
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        print(f"{num_gpus} GPU Available.")
        for i in range(num_gpus):
            gpu_info = torch.cuda.get_device_properties(i)
            print(f"GPU {i}: {gpu_info.name}")
            print(f"  Total Memory:          {gpu_info.total_memory / 1024 ** 2} MB")
            print(f"  Multi Processor Count: {gpu_info.multi_processor_count}")
            print(f"  Compute Capability:    {gpu_info.major}.{gpu_info.minor}")
    else:
        print("CUDA is unavailable.")
    print('-' * 50)


def validate_hpo_budget(args):
    if not isinstance(getattr(args, "require_complete_trials", False), bool):
        raise ValueError("require_complete_trials must be a boolean")
    budget = args.n_trials
    if isinstance(budget, bool) or not isinstance(budget, Integral) or budget < 1:
        raise ValueError("n_trials must be a positive integer")
    timeout = getattr(args, "hpo_timeout", None)
    if timeout is not None and (
        isinstance(timeout, bool) or not isinstance(timeout, Real)
        or not isfinite(timeout) or timeout <= 0
    ):
        raise ValueError("hpo_timeout must be a finite positive number of seconds")
    return timeout


def completed_trials(study, args):
    """Enforce an optional full budget before accepting a study's best configuration."""
    from optuna.trial import TrialState

    complete = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
    if getattr(args, "require_complete_trials", False):
        count = sum(t.value is not None and isfinite(t.value) for t in complete)
        if count != args.n_trials or count != len(complete):
            raise RuntimeError(
                f"{args.model_type}: {count} of {args.n_trials} required trials produced finite scores. "
                "Check trial errors and the search time limit before retrying."
            )
    return complete


def _prepare_tuning_config(config, space):
    """Prepare a private copy before hashing, sampling or recording trials."""
    supplied = deepcopy(config)
    model = supplied.get("model", {})
    c_space = space.get("model", {}).get("C")
    if c_space and c_space[0] == "$logreg_C":
        # This sampler controls both C and penalty, including the implicit L2 trials.
        model.pop("penalty", None)

    weights = model.get("class_weight")
    if isinstance(weights, dict):
        # np.unique and compute_class_weight produce NumPy scalars. JSON
        # requires native keys even when a custom value encoder is provided.
        def native(value):
            return value.item() if isinstance(value, np.generic) else value

        model["class_weight"] = {native(k): native(v) for k, v in weights.items()}
    return supplied


def _apply_fixed_options(candidate, supplied, space):
    """Keep caller options outside the search, including typed keys lost in JSON."""
    for key, value in supplied.items():
        if key not in space:
            candidate[key] = deepcopy(value)
        elif isinstance(space[key], dict):
            _apply_fixed_options(candidate.setdefault(key, {}), value, space[key])
    return candidate


def tune_hyper_parameters(args, opt_space, train_val_data, info, *, score_candidate=None,
                          persist=False, recovery=None, min_train_rows=None):
    """
    Tune hyper-parameters.

    :args: argparse.Namespace, arguments
    :opt_space: dict, search space
    :train_val_data: tuple, training and validation data
    :info: dict, information about the dataset
    :min_train_rows: smallest inner training context for cross-validated tuning
    :return: argparse.Namespace, arguments
    """
    import optuna
    import optuna.samplers
    import optuna.trial
    from TALENT.benchmark.measurement import elapsed_call
    from TALENT.benchmark.scoring import Scorer
    from TALENT.model.method_registry import Architecture, get_method_spec
    spec = get_method_spec(args.model_type)
    if not spec.supports_hpo:
        raise ValueError(f"Method {args.model_type!r} does not support HPO. Disable tuning.")
    timeout = validate_hpo_budget(args)
    if getattr(args, "require_complete_trials", False) and spec.architecture == Architecture.DEEP:
        epochs = getattr(args, "max_epoch", 1)
        if isinstance(epochs, bool) or not isinstance(epochs, Integral) or epochs < 1:
            raise ValueError("Strict tuning requires a positive integer max_epoch for deep models")
    args.hpo_time = 0.0
    from TALENT.model.lib.tuning_metric import (
        validate_tune_metric, assert_tune_metric_supported, resolve_tune_metric,
    )
    # Validate here as well so the CLI path fails fast on a typo (the Python
    # API already validates before calling this function).
    tune_metric = validate_tune_metric(resolve_tune_metric(args), is_regression=info['task_type'] == 'regression')
    if score_candidate is None and not isinstance(tune_metric, Scorer):
        assert_tune_metric_supported(args.model_type, args)
    # The tuned config depends on the objective, so a metric-specific search
    # gets its own cache file; tune_metric=None keeps the historical filename.
    tuned_config_path = None if isinstance(tune_metric, Scorer) else osp.join(
        args.save_path,
        '{}-tuned.json'.format(args.model_type) if tune_metric is None
        else '{}-tuned-{}.json'.format(args.model_type, tune_metric),
    )

    search_space = deepcopy(opt_space[args.model_type])
    encoding_section = "training" if "training" in search_space else "fit"
    encoding = search_space.setdefault(encoding_section, {})
    # Candidates must fit the outer training partition and every inner fold.
    n_rows = min_train_rows
    if train_val_data is not None:
        outer_rows = len(train_val_data[2]["train"])
        n_rows = outer_rows if n_rows is None else min(outer_rows, n_rows)

    if getattr(args, "num_policy", "none") != "none" and (
        train_val_data is None or train_val_data[0] is not None
    ):
        bins = encoding.setdefault("n_bins", ["int", 2, 256])
        if n_rows is not None and bins[0] == "int":
            # compute_bins requires 1 < n_bins < len(X).
            bins[1] = max(bins[1], 2)
            bins[2] = min(bins[2], n_rows - 1)
            if bins[1] > bins[2]:
                raise ValueError("No n_bins value fits the smallest training partition")

    if args.model_type == "knn" and n_rows is not None:
        neighbors = search_space["model"].get("n_neighbors")
        if neighbors and neighbors[0] == "int":
            neighbors[2] = min(neighbors[2], n_rows)
            if neighbors[1] > neighbors[2]:
                raise ValueError("No n_neighbors value fits the smallest training partition")

    # Adapters can replace args.config while fitting a trial. Keep the original
    # options separate and never mix them with the default search cache.
    supplied = {}
    if getattr(args, "_config_supplied", False):
        supplied = _prepare_tuning_config(args.config, search_space)
    if args.model_type == "iltm" and supplied:
        from TALENT.model.methods.iltm import iLTMMethod

        fixed_model = supplied.setdefault("model", {})
        general = supplied.get("general") or {}
        if "n_estimators" in general:
            # Match resolve_n_estimators and never sample an overridden value.
            search_space["model"].pop("n_ensemble", None)
            fixed_model["n_ensemble"] = general["n_estimators"]
        local = iLTMMethod.local_checkpoint(general, fixed_model)
        recipe = iLTMMethod.explicit_mix(fixed_model)
        if local is not None or recipe is not None:
            for key in ("checkpoint", "checkpoint_mix"):
                fixed_model.pop(key, None)
                search_space["model"].pop(key, None)
            if local is not None:
                supplied["general"] = {**general, "model_path": local}
            else:
                fixed_model["checkpoint_mix"] = recipe
    if supplied and tuned_config_path is not None:
        from joblib import hash as hash_config
        key = hash_config((supplied, search_space))
        tuned_config_path = f"{osp.splitext(tuned_config_path)[0]}-{key}.json"

    def sample_config(trial):
        config = {}
        trial_space = search_space
        if args.model_type == "iltm" and "checkpoint_mix" in search_space["model"]:
            # A mixed recipe selects all its own checkpoints. Keep the full
            # search space for merging fixed options and for cache identity.
            model_space = search_space["model"].copy()
            mix = sample_parameters(trial, {"checkpoint_mix": model_space.pop("checkpoint_mix")}, supplied)
            if mix["checkpoint_mix"] is not None:
                model_space.pop("checkpoint", None)
            config["model"] = mix
            trial_space = {**search_space, "model": model_space}
        merge_sampled_parameters(config, sample_parameters(trial, trial_space, supplied))
        config[encoding_section].setdefault("n_bins", getattr(args, "n_bins", 2))
        requested = getattr(args, 'device', None)
        if requested is None and getattr(args, 'gpu', None) in ('cpu', ''):
            requested = 'cpu'
        device = get_device(requested)
        if args.model_type == 'xgboost' and device.type == 'cuda':
            # XGBoost >= 2.0 GPU API: tree_method='hist' + device='cuda'.
            # The legacy 'gpu_hist' / 'gpu_id' form was deprecated in 2.0 and
            # removed in 3.0, so we use the modern form to stay compatible
            # across the supported XGBoost range.
            config['model']['tree_method'] = 'hist'
            config['model']['device'] = str(device)
            config['fit']["verbose"] = False
        elif args.model_type == 'catboost' and device.type == 'cuda':
            config['fit']["logging_level"] = "Silent"

        elif args.model_type == 'RandomForest':
            config['model'].setdefault('max_depth', 12)

        if args.model_type in ['resnet']:
            config['model']['activation'] = 'relu'
            config['model']['normalization'] = 'batchnorm'

        if args.model_type in ['ftt', 't2gformer']:
            config['model'].setdefault('prenormalization', False)
            config['model'].setdefault('initialization', 'xavier')
            config['model'].setdefault('activation', 'reglu')
            config['model'].setdefault('n_heads', 8)
            config['model'].setdefault('d_token', 64)
            config['model'].setdefault('token_bias', True)
            config['model'].setdefault('kv_compression', None)
            config['model'].setdefault('kv_compression_sharing', None)

        if args.model_type in ['excelformer']:
            config['model'].setdefault('prenormalization', False)
            config['model'].setdefault('kv_compression', None)
            config['model'].setdefault('kv_compression_sharing', None)
            config['model'].setdefault('token_bias', True)
            config['model'].setdefault('init_scale', 0.01)
            config['model'].setdefault('n_heads', 8)

        if args.model_type in ["node"]:
            config["model"].setdefault("choice_function", "sparsemax")
            config["model"].setdefault("bin_function", "sparsemoid")

        if args.model_type in ['tabr']:
            config['model']["num_embeddings"].setdefault('type', 'PLREmbeddings')
            config['model']["num_embeddings"].setdefault('lite', True)
            config['model'].setdefault('d_multiplier', 2.0)
            config['model'].setdefault('mixer_normalization', 'auto')
            config['model'].setdefault('dropout1', 0.0)
            config['model'].setdefault('normalization', "LayerNorm")
            config['model'].setdefault('activation', "ReLU")

        if args.model_type in ['mlp_plr']:
            config['model']["num_embeddings"].setdefault('type', 'PLREmbeddings')
            config['model']["num_embeddings"].setdefault('lite', True)

        if args.model_type in ['ptarl']:
            config['model']['n_clusters'] = 20
            config['model']["regularize"] = True
            config['general']["diversity"] = True
            config['general']["ot_weight"] = 0.25
            config['general']["diversity_weight"] = 0.25
            config['general']["r_weight"] = 0.25

        if args.model_type in ['modernNCA', 'tabm']:
            config['model']["num_embeddings"].setdefault('type', 'PLREmbeddings')
            config['model']["num_embeddings"].setdefault('lite', True)

        if args.model_type in ['tabm']:
            config['model']['backbone'].setdefault('type', 'MLP')
            config['model'].setdefault("arch_type", "tabm")
            config['model'].setdefault("k", 32)

        if args.model_type in ['danets']:
            config['general']['k'] = 5
            config['general']['virtual_batch_size'] = 256

        if args.model_type in ['dcn2']:
            config['model']['stacked'] = False

        if args.model_type in ['grownet']:
            config["ensemble_model"]["lr"] = 1.0
            config['model']["sparse"] = False
            config["training"]['lr_scaler'] = 3

        if args.model_type in ['autoint']:
            config['model'].setdefault('prenormalization', False)
            config['model'].setdefault('initialization', 'xavier')
            config['model'].setdefault('activation', 'relu')
            config['model'].setdefault('n_heads', 8)
            config['model'].setdefault('d_token', 64)
            config['model'].setdefault('kv_compression', None)
            config['model'].setdefault('kv_compression_sharing', None)

        if args.model_type in ['protogate']:
            config['training'].setdefault('lam', 1e-3)
            config['training'].setdefault('pred_coef', 1)
            config['training'].setdefault('sorting_tau', 16)
            config['training'].setdefault('feature_selection', True)
            config['model'].setdefault('a', 1)
            config['model'].setdefault('sigma', 0.5)

        if args.model_type in ['grande']:
            config['model'].setdefault('from_logits', True)
            config['model'].setdefault('use_class_weights', True)
            config['model'].setdefault('bootstrap', False)

        if args.model_type in ['amformer']:
            config['model'].setdefault('heads', 8)
            config['model'].setdefault('groups', [54, 54, 54, 54])
            config['model'].setdefault('sum_num_per_group', [32, 16, 8, 4])
            config['model'].setdefault("prod_num_per_group", [6, 6, 6, 6])
            config['model'].setdefault("cluster", True)
            config['model'].setdefault("target_mode", "mix")
            config['model'].setdefault("token_descent", False)

        if config.get('config_type') == 'trv4':
            if config['model']['activation'].endswith('glu'):
                # This adjustment is needed to keep the number of parameters roughly in the
                # same range as for non-glu activations
                config['model']['d_ffn_factor'] *= 2 / 3

        return _apply_fixed_options(config, supplied, search_space)

    def objective(trial):
        config = sample_config(trial)
        trial.set_user_attr("config", config)
        if getattr(args, "require_complete_trials", False):
            # The single-split search reuses the adapter across candidates.
            method.trlog["best_res"] = float("nan")
        method.fit(train_val_data, info, train=True, config=config)
        score = float(method.trlog['best_res'])
        if not np.isfinite(score):
            raise ValueError("non-finite validation objective")
        return score

    benchmark_search = persist or score_candidate is not None or isinstance(tune_metric, Scorer)
    # A cached best configuration alone cannot certify the number of successful trials.
    reuse_config = not benchmark_search and not getattr(args, "require_complete_trials", False)
    if reuse_config and osp.exists(tuned_config_path) and not args.retune:
        with open(tuned_config_path, 'rb') as fp:
            args.config = json.load(fp)
    else:
        # get data property. The optimization direction follows the configured
        # tune_metric (defaults to minimize for regression / maximize for
        # classification when tune_metric is unset).
        from TALENT.model.lib.tuning_metric import study_direction
        is_reg = info['task_type'] == 'regression'
        direction = study_direction(args, is_reg)
        if is_reg:
            for key in search_space['model'].keys():
                if 'dropout' in key and '?' not in search_space['model'][key][0]:
                    search_space['model'][key][0] = '?' + search_space['model'][key][0]
                    search_space['model'][key].insert(1, 0.0)

        if benchmark_search:
            from TALENT.benchmark.study import optimize_candidates
            best = optimize_candidates(args, info, train_val_data, direction,
                                       sample_config, score_candidate, persist, recovery)
            args.config = _apply_fixed_options(best, supplied, search_space)
            return args

        method = get_method(args.model_type)(args, info['task_type'] == 'regression')

        study = optuna.create_study(
            direction=direction,
            sampler=optuna.samplers.TPESampler(seed=0),
        )
        _, args.hpo_time = elapsed_call(
            "hpo_seconds", getattr(args, "device", None), study.optimize, objective,
            n_trials=args.n_trials, timeout=timeout, catch=(Exception,),
            show_progress_bar=True,
        )
        if not completed_trials(study, args):
            raise RuntimeError(f"No Optuna trial completed successfully for {args.model_type}")
        print('Best Hyper-Parameters')
        args.config = study.best_trial.user_attrs["config"]
        print(args.config)
        from TALENT.benchmark.checkpoint import atomic_file
        payload = json.dumps(args.config, sort_keys=True, indent=4)
        with atomic_file(Path(tuned_config_path)) as fp:
            fp.write(payload.encode("utf-8"))
    _apply_fixed_options(args.config, supplied, search_space)
    return args


def get_method(model):
    """
    Get the method class.

    :model: str, model name
    :return: class, method class

    Implementation: delegates to the unified registry in
    ``TALENT.model.method_registry`` (single source of truth).
    """
    from TALENT.model.method_registry import get_method_class
    try:
        return get_method_class(model)
    except KeyError as e:
        raise NotImplementedError(str(e)) from None

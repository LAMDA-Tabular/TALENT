"""Public Python API for TALENT.

TALENT was originally designed as a CLI tool with `train_model_deep.py` /
`train_model_classical.py` driving everything through argparse on
`sys.argv`. This module exposes the same functionality as a regular Python
API, so downstream code (notebooks, benchmarking pipelines, scikit-learn
wrappers) can call into TALENT without manipulating argv.

Quick examples
--------------

>>> import TALENT
>>> from TALENT.model.lib.data import get_dataset
>>>
>>> train_val, test, info = get_dataset("bank", "./example_datasets")
>>> result = TALENT.run("catboost", train_val, test, info)
>>> result.metrics, result.metric_names
>>> result.predictions  # in original target scale for regression

>>> # Hyperparameter tuning:
>>> result = TALENT.run("mlp", train_val, test, info, tune=True, n_trials=50)

>>> # Multiple seeds, aggregated:
>>> result = TALENT.run("tabpfn_v3", train_val, test, info, seed_num=3)
>>> result.metrics_mean, result.metrics_std

>>> # Introspect a method:
>>> spec = TALENT.get_method_spec("tabpfn_v2")
>>> spec.cat_policy, spec.normalization, spec.supports_hpo

>>> # List methods by capability:
>>> from TALENT.model.method_registry import Architecture
>>> [s.name for s in TALENT.list_methods(architecture=Architecture.DEEP)]

The CLI scripts continue to work unchanged. Both surfaces go through the
same `MethodSpec` registry, so adding a new method requires no changes to
either dispatch layer. The adapter also needs its method configuration.
"""

from __future__ import annotations

import os
import json
import tempfile
from copy import copy, deepcopy
from numbers import Integral, Real
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import importlib.resources as pkg_resources
import numpy as np

from TALENT.benchmark.scoring import Scorer, _task_classes
from TALENT.model.method_registry import (
    METHOD_REGISTRY,
    MethodSpec,
    Architecture,
    Hardware,
    OutputType,
    get_method_spec,
    get_method_class,
    list_methods,
    deep_method_names,
    classical_method_names,
    all_method_names,
)

if TYPE_CHECKING:
    from TALENT.benchmark.cv import CrossValidationResult, cross_validate, cross_validate_from_dataset, make_folds


# ----------------------------------------------------------------------------
#  Result dataclass
# ----------------------------------------------------------------------------

@dataclass
class RunResult:
    """Output of a single :func:`run` call.

    For single-seed runs, the ``*_mean`` / ``*_std`` fields equal the
    single value and ``0.0`` respectively, so the API shape is stable.

    ``fit_time`` and ``predict_time`` are elapsed seconds for the adapter's
    full fit and test prediction calls, averaged across seeds. Tuning and
    the evaluator's separate validation prediction are excluded.
    ``validation_predict_time`` measures that separate validation prediction.
    It is zero when skipped and ``None`` when its time is unavailable.
    ``fit_role`` describes that call. For a frozen in-context adapter,
    ``parameter_training_time`` is zero even when support preparation takes
    time. Other fits do not isolate parameter optimization from preprocessing.
    ``hpo_time`` is the wall time of the shared Optuna search in seconds.
    It is zero when the run skips tuning or reuses a tuned configuration.

    Notes on the prediction-related fields:

    - ``predictions`` is the method's *raw* output (logits for some
      methods, probabilities for others, regression scalars for regressors).
      Regression predictions are returned on the **original target scale**
      (i.e. denormalized).
    - ``predict_proba`` is a uniform ``(N, K)`` probability array for
      every classifier regardless of whether its native output is logits
      or probabilities. ``None`` for regression and class-label-only
      methods.
    - ``predict_labels`` uses ``argmax(predict_proba)`` by default.
      Binary classifiers can use a supplied or explicitly tuned threshold.
    - ``threshold`` is the binary threshold applied, or ``None`` by default.
    """
    predictions: np.ndarray
    loss: float
    metrics: Tuple[float, ...]
    metric_names: Tuple[str, ...]
    fit_time: float
    predict_time: float

    # Multi-seed aggregates (filled when seed_num > 1)
    loss_mean: float = 0.0
    loss_std: float = 0.0
    metrics_mean: Tuple[float, ...] = field(default_factory=tuple)
    metrics_std: Tuple[float, ...] = field(default_factory=tuple)
    per_seed: List[Dict[str, Any]] = field(default_factory=list)

    # Standardized probabilistic output + tuned threshold (last seed)
    predict_proba: Optional[np.ndarray] = None
    predict_labels: Optional[np.ndarray] = None
    threshold: Optional[float] = None

    # Bookkeeping
    method_type: str = ""
    config: Dict[str, Any] = field(default_factory=dict)
    save_path: Optional[str] = None

    # Runtime identity for the final seed.
    provenance: Dict[str, Any] = field(default_factory=dict)
    measurements: Dict[str, Any] = field(default_factory=dict)
    split_id: Optional[str] = None
    hpo_time: Optional[float] = None
    validation_predictions: Optional[np.ndarray] = None
    validation_predict_proba: Optional[np.ndarray] = None

    fit_role: Optional[str] = None
    validation_predict_time: Optional[float] = None

    @property
    def parameter_training_time(self) -> Optional[float]:
        """Seconds spent training downstream model parameters, when known."""
        return 0.0 if self.fit_role == "context_setup" else None

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-safe summary, using null for unavailable or undefined values."""
        def number(value):
            return float(value) if value is not None and np.isfinite(value) else None

        def metrics(values):
            return {name: number(value) for name, value in zip(self.metric_names, values)}

        return {
            "method_type": self.method_type,
            "loss": number(self.loss),
            "loss_mean": number(self.loss_mean),
            "loss_std": number(self.loss_std),
            "metrics": metrics(self.metrics),
            "metrics_mean": metrics(self.metrics_mean),
            "metrics_std": metrics(self.metrics_std),
            "fit_time": number(self.fit_time),
            "fit_role": self.fit_role,
            "parameter_training_time": number(self.parameter_training_time),
            "hpo_time": number(self.hpo_time),
            "predict_time": number(self.predict_time),
            "validation_predict_time": number(self.validation_predict_time),
            "threshold": number(self.threshold),
            "save_path": os.fsdecode(self.save_path) if self.save_path is not None else None,
        }


# ----------------------------------------------------------------------------
#  Args builder (replaces argparse + sys.argv for programmatic use)
# ----------------------------------------------------------------------------

# Default values that mirror configs/deep_configs.json and classical_configs.json
# but are baked in so the API works even when no JSON file is found.
_DEEP_DEFAULTS = {
    "dataset": "",
    "max_epoch": 200,
    "batch_size": 1024,
    "normalization": "standard",
    "num_nan_policy": "mean",
    "cat_nan_policy": "new",
    "cat_policy": "indices",
    "num_policy": "none",
    "n_bins": 2,
    "cat_min_frequency": 0.0,
    "n_trials": 50,
    "seed_num": 1,
    "workers": 0,
    "gpu": "0",
    "tune": False,
    "retune": False,
    "evaluate_option": "best-val",
    "dataset_path": "./data",
    "model_path": "./checkpoints",
    "use_float": False,
}

_CLASSICAL_DEFAULTS = {
    "dataset": "",
    "normalization": "standard",
    "num_nan_policy": "mean",
    "cat_nan_policy": "new",
    "cat_policy": "ohe",
    "num_policy": "none",
    "n_bins": 2,
    "cat_min_frequency": 0.0,
    "n_trials": 50,
    "seed_num": 1,
    "gpu": "0",
    "tune": False,
    "retune": False,
    "dataset_path": "./data",
    "model_path": "./checkpoints",
    "evaluate_option": "best-val",
    "use_float": False,
}


def _try_load_packaged_defaults(filename: str) -> Dict[str, Any]:
    """Best-effort: load packaged `configs/<filename>` defaults if present."""
    try:
        import TALENT
        with pkg_resources.files(TALENT).joinpath(f"configs/{filename}").open("r") as f:
            return json.load(f)
    except Exception:
        return {}


def _try_load_method_config(model_type: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return (default_config, opt_space_config) for `model_type` from
    packaged JSONs. Returns empty dicts if not available.
    """
    default_cfg: Dict[str, Any] = {}
    opt_cfg: Dict[str, Any] = {}
    try:
        import TALENT
        with pkg_resources.files(TALENT).joinpath(f"configs/default/{model_type}.json").open("r") as f:
            default_cfg = json.load(f)
    except Exception:
        pass
    try:
        import TALENT
        with pkg_resources.files(TALENT).joinpath(f"configs/opt_space/{model_type}.json").open("r") as f:
            opt_cfg = json.load(f)
    except Exception:
        pass
    return default_cfg, opt_cfg


def _validate_seed_num(count):
    if not isinstance(count, Integral) or isinstance(count, bool) or count < 1:
        raise ValueError("seed_num must be a positive integer")


def _check_single_split_options(options):
    for name in ("cv", "split_seed", "val_fraction", "groups", "timestamps", "gap",
                 "vary_validation_seed", "hpo_cv", "threshold_cv", "resume_dir", "resume_key"):
        if options.get(name) is not None:
            raise ValueError(f"{name} is a cross-validation option. Pass it directly to "
                             "TALENT.cross_validate() or TALENT.cross_validate_from_dataset().")


def _set_bin_count(args, spec, *, from_config):
    """Keep the adapter's encoding settings and the public argument in sync."""
    section = "training" if spec.architecture == Architecture.DEEP else "fit"
    settings = args.config.setdefault(section, {})
    if from_config and "n_bins" in settings:
        args.n_bins = settings["n_bins"]
    settings["n_bins"] = getattr(args, "n_bins", 2)


def build_args(
    model_type: str,
    *,
    save_path: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    apply_spec_constraints: bool = True,
    **overrides,
) -> SimpleNamespace:
    """Build an `args` namespace equivalent to what argparse would produce.

    Parameters
    ----------
    model_type : str
        Name from the method registry (e.g. ``"tabpfn_v2"``, ``"catboost"``).
    save_path : str, optional
        Working directory for checkpoints / tuned configs. If None, a fresh
        temp directory is created.
    config : dict, optional
        Method config (``{"model": {...}, "training": {...}, "general": {...}}``).
        If None, the packaged default config is loaded.
    apply_spec_constraints : bool, default True
        If True, override `cat_policy`, `normalization`, and `num_policy`
        with the values required by the method spec (so the asserts in
        each method's `__init__` cannot fail).
    **overrides
        Anything else (``seed``, ``batch_size``, ``max_epoch``, ``tune``,
        ``n_trials``, ...). These override the defaults and any packaged
        config values.

    Returns
    -------
    SimpleNamespace
        Drop-in replacement for `argparse.Namespace`, accepted by every
        Method class.
    """
    _check_single_split_options(overrides)
    spec = get_method_spec(model_type)

    # Start from architecture-appropriate defaults
    base = (_DEEP_DEFAULTS if spec.architecture == Architecture.DEEP
            else _CLASSICAL_DEFAULTS).copy()

    # Layer in packaged config defaults if they exist
    packaged = _try_load_packaged_defaults(
        "deep_configs.json" if spec.architecture == Architecture.DEEP
        else "classical_configs.json"
    )
    for k, v in packaged.items():
        if k in base:  # only override known fields, ignore extras
            base[k] = v

    # User overrides win
    base["model_type"] = model_type
    for k, v in overrides.items():
        base[k] = v

    # Enforce method-spec preprocessing constraints
    if apply_spec_constraints:
        if spec.cat_policy is not None and base.get("cat_policy") not in spec.cat_policy:
            base["cat_policy"] = spec.cat_policy[0]
        if spec.normalization is not None:
            base["normalization"] = spec.normalization
        if spec.num_policy is not None:
            base["num_policy"] = spec.num_policy

    _validate_seed_num(base["seed_num"])

    # Resolve save_path
    if save_path is None:
        save_path = tempfile.mkdtemp(prefix=f"talent-{model_type}-")
    base["save_path"] = save_path
    os.makedirs(save_path, exist_ok=True)

    # Default seed
    base.setdefault("seed", 0)

    # Only caller-supplied settings outside the search space stay fixed during HPO.
    base["_config_supplied"] = config is not None
    if config is None:
        default_cfg, _ = _try_load_method_config(model_type)
        # default_cfg is wrapped one level: { model_type: { model/training/general } }
        if model_type in default_cfg:
            config = default_cfg[model_type]
        else:
            # Minimal fallback so methods that read training/lr etc. still work
            config = {"model": {}, "training": {}, "general": {}}
    else:
        # Propagation of preprocessing options and tuning both update nested keys.
        config = deepcopy(config)
    base["config"] = config

    base.setdefault("tune_metric", None)
    args = SimpleNamespace(**base)
    _set_bin_count(args, spec, from_config=args._config_supplied and "n_bins" not in overrides)

    # Validate so we fail with a readable message rather than an obscure assert.
    if apply_spec_constraints:
        spec.validate_args(args)

    return args


# ----------------------------------------------------------------------------
#  Core run function
# ----------------------------------------------------------------------------

def _aggregate_metrics(per_seed: List[Dict[str, Any]], metric_names: Tuple[str, ...]):
    losses = np.array([s["loss"] for s in per_seed], dtype=float)
    metrics_matrix = np.array([list(s["metrics"]) for s in per_seed], dtype=float)
    return (
        float(losses.mean()),
        float(losses.std()),
        tuple(metrics_matrix.mean(axis=0).tolist()),
        tuple(metrics_matrix.std(axis=0).tolist()),
    )


def run(
    model_type: str,
    train_val_data: Tuple[Any, Any, Any],
    test_data: Tuple[Any, Any, Any],
    info: Dict[str, Any],
    *,
    config: Optional[Dict[str, Any]] = None,
    args: Optional[SimpleNamespace] = None,
    seed: Optional[int] = None,
    seed_num: Optional[int] = None,
    tune: Optional[bool] = None,
    n_trials: Optional[int] = None,
    save_path: Optional[str] = None,
    return_method: bool = False,
    verbose: bool = False,
    tune_threshold: bool = False,
    threshold_metric: Union[str, Scorer] = "f1",
    decision_threshold: Optional[Union[float, Dict[int, float]]] = None,
    tune_metric: Optional[Union[str, Scorer]] = None,
    scoring: Optional[Scorer] = None,
    return_validation_predictions: bool = False,
    val_limit: Optional[int] = None,
    test_limit: Optional[int] = None,
    holdout_seed: int = 0,
    holdout_timestamps=None,
    measure: bool = False,
    hash_checkpoint: bool = False,
    _benchmark_search=None,
    **arg_overrides,
) -> RunResult:
    """Fit a TALENT method on ``train_val_data`` and predict on ``test_data``.

    Parameters
    ----------
    model_type : str
        Name from the registry (``TALENT.list_methods()`` to enumerate).
    train_val_data : (N, C, y)
        Tuple of dicts keyed by 'train' / 'val'. With a fixed-configuration
        adapter supporting train-only fits, the 'val' key may be omitted from
        every dict. The standard training and validation form is returned by
        :func:`TALENT.model.lib.data.get_dataset`. Each element may be
        ``None`` if the dataset has no numerical / categorical features.
    test_data : (N, C, y)
        Same shape as `train_val_data` but keyed by ``'test'``.
    info : dict
        Dataset info dict (`task_type`, `n_num_features`, `n_cat_features`).
    config : dict, optional
        Method-specific config. If None, the packaged default is used.
        During tuning, sampled parameters override the corresponding entries.
        The packaged LogReg search controls both C and penalty.
        When replaying a config, an explicit n_bins overrides the saved value.
    args : SimpleNamespace, optional
        Arguments built for this method. Its fields are used as defaults; explicit
        per-call kwargs below override matching fields. Pass the output of
        :func:`build_args` here when you want fine control.
    seed : int, optional
        Random seed (used when seed_num == 1). Defaults to 0 when `args` is
        not supplied.
    seed_num : int, optional
        Run multiple seeds (0..seed_num-1) and aggregate metrics. The
        returned `predictions` are from the *last* seed; per-seed details
        are in `result.per_seed`. Defaults to 1 when `args` is not supplied.
    tune : bool, optional
        If True and the method supports HPO, run Optuna tuning first. Defaults
        to False when `args` is not supplied.
    hpo_timeout : float, optional keyword
        Time budget in seconds for each Optuna search. An in-progress trial may
        finish after the budget. The final fit is outside the budget.
    n_trials : int, optional
        Optuna trial budget (when tune=True). Defaults to 50 when `args` is
        not supplied.
    require_complete_trials : bool, optional keyword
        When true, require a finite score for every requested trial before
        refitting. Skip cached configurations without a trial history.
    save_path : str, optional
        Where to save checkpoints / tuned configs. Auto-generated if None.
    return_method : bool, default False
        If True, attach the fitted method object to ``result.method``.
        Adds RAM cost, so off by default.
    verbose : bool, default False
        Print the method and seed at the start of each fit.
    tune_threshold : bool, default False
        By default, probabilistic classifiers use argmax without an extra
        validation prediction. Set True for binary classification to optimise
        ``threshold_metric`` on validation and apply the threshold to
        Accuracy / F1 / Avg_Recall / Avg_Precision. Threshold-independent
        metrics (LogLoss, AUC, Brier, ECE) are unaffected. Has no effect
        on regression or multiclass tasks.
    threshold_metric : str or Scorer
        Which metric to optimise when tuning the threshold. Default ``"f1"``.
    decision_threshold : float or dict of seed to float, optional
        Apply a previously selected binary threshold instead of tuning one on validation.
    scoring : Scorer, optional
        Append this metric to the evaluation of each seed.
    return_validation_predictions : bool, default False
        Retain raw validation predictions and available probabilities per seed.
    val_limit, test_limit : int, optional
        Maximum rows to evaluate in each supplied holdout. Selection is fixed
        across tuning and model seeds, stratified for classification, and uniform
        for regression. The original positions of reduced holdouts are in
        ``result.provenance["holdout_indices"]``.
    holdout_seed : int, default 0
        Seed for selecting holdout rows independently of the model seed.
    holdout_timestamps : dict, optional
        Ordered timestamps keyed by 'val' or 'test'. For each supplied split
        retain its most recent complete timestamp blocks within its row budget.
    tune_metric : str or Scorer, optional
        Metric optimised during hyper-parameter search (e.g. ``"AUC"``,
        ``"R2"``, ``"RMSE"``, ``"LogLoss"``). ``None`` (default) keeps TALENT's
        historical HPO objective (validation Accuracy for classification,
        MAE/RMSE for regression). See
        ``TALENT.model.lib.tuning_metric.supported_tune_metrics()``. TabNet,
        PTaRL and TabCaps have fixed internal validation metrics. A custom
        Scorer evaluates the candidate checkpoint independently of early stopping.
    measure : bool, default False
        Record per-seed wall times, observed device and context, checkpoint
        identity, and sampled process memory in `result.measurements`.
    hash_checkpoint : bool, default False
        With measurement enabled, also hash a resolved local checkpoint file.
    **arg_overrides
        Passed through to :func:`build_args`. An explicit device takes priority
        over gpu, which selects a single index among the visible CUDA devices.

    Returns
    -------
    RunResult
    """
    spec = get_method_spec(model_type)

    if hash_checkpoint and not measure:
        raise ValueError("hash_checkpoint requires measure=True")

    # Build args if not provided. With a pre-built args object, preserve its
    # values unless the caller explicitly passes the matching optional kwarg.
    if args is None:
        seed = 0 if seed is None else seed
        seed_num = 1 if seed_num is None else seed_num
        tune = False if tune is None else tune
        n_trials = 50 if n_trials is None else n_trials
        args = build_args(
            model_type,
            save_path=save_path,
            config=config,
            seed=seed,
            seed_num=seed_num,
            tune=tune,
            n_trials=n_trials,
            tune_metric=tune_metric,
            **arg_overrides,
        )
    else:
        _check_single_split_options(arg_overrides)
        if getattr(args, "model_type", model_type) != model_type:
            raise ValueError(
                f"Prebuilt args are for {args.model_type!r}, but run() requested {model_type!r}."
            )
        args = copy(args)
        args.config = deepcopy(config if config is not None else getattr(args, "config", {}))
        args.model_type = model_type
        for key, value in arg_overrides.items():
            setattr(args, key, value)
        if config is not None:
            args._config_supplied = True
        if config is not None or "n_bins" in arg_overrides:
            _set_bin_count(args, spec, from_config="n_bins" not in arg_overrides)
        if seed is not None:
            args.seed = seed
        if seed_num is not None:
            args.seed_num = seed_num
        if tune is not None:
            args.tune = tune
        if n_trials is not None:
            args.n_trials = n_trials
        if save_path is not None:
            args.save_path = save_path
            os.makedirs(save_path, exist_ok=True)
        if tune_metric is not None:
            args.tune_metric = tune_metric
        args.seed = getattr(args, "seed", 0)
        args.seed_num = getattr(args, "seed_num", 1)
        _validate_seed_num(args.seed_num)
        args.tune = getattr(args, "tune", False)
        args.n_trials = getattr(args, "n_trials", 50)
        args.tune_metric = getattr(args, "tune_metric", None)

    from TALENT.model.lib.tuning_metric import (
        validate_tune_metric, assert_tune_metric_supported,
    )
    task = info.get("task_type")
    is_regression = _task_classes(task, train_val_data[2]["train"]) is None
    train_only = "val" not in train_val_data[2]
    if train_only:
        if any(set(part) != {"train"} for part in train_val_data if part is not None):
            raise ValueError("Train-only inputs must consistently contain only the 'train' partition")
        if args.tune or return_validation_predictions or val_limit is not None or (
            holdout_timestamps is not None and "val" in holdout_timestamps
        ):
            raise ValueError("HPO, validation predictions and validation limits require validation rows")
        if info.get("task_type") == "binclass" and tune_threshold and decision_threshold is None:
            raise ValueError("Threshold tuning requires validation rows; set tune_threshold=False")
    holdout_indices = {}
    if val_limit is not None or test_limit is not None:
        from TALENT.benchmark.splits import _limit_presplit_holdout
        times = {} if holdout_timestamps is None else holdout_timestamps
        if not isinstance(times, dict) or set(times) - {"val", "test"}:
            raise ValueError("holdout_timestamps must be a mapping keyed by 'val' or 'test'")
        val_seed, test_seed = np.random.SeedSequence(holdout_seed).spawn(2)
        train_val_data, val_rows = _limit_presplit_holdout(
            train_val_data, "val", val_limit, np.random.default_rng(val_seed), not is_regression, times.get("val")
        )
        test_data, test_rows = _limit_presplit_holdout(
            test_data, "test", test_limit, np.random.default_rng(test_seed), not is_regression, times.get("test")
        )
        holdout_indices = {name: rows for name, rows in (("val", val_rows), ("test", test_rows)) if rows is not None}
    validate_tune_metric(args.tune_metric, is_regression=is_regression)
    if scoring is not None:
        if not isinstance(scoring, Scorer):
            raise TypeError("scoring requires a TALENT.Scorer")
        validate_tune_metric(scoring, is_regression=is_regression)
    for scorer in (scoring, args.tune_metric):
        if isinstance(scorer, Scorer) and scorer.response == "proba" and spec.output_type == OutputType.CLASS_LABELS:
            raise ValueError(f"{model_type} cannot supply probabilities for {scorer.name!r}")
    if isinstance(threshold_metric, Scorer) or (task == "binclass" and tune_threshold and decision_threshold is None):
        from TALENT.model.lib.threshold import resolve_threshold_metric

        resolve_threshold_metric(threshold_metric)

    if args.tune and not spec.supports_hpo:
        raise ValueError(
            f"Method {model_type!r} does not support HPO. "
            f"Set tune=False or pick a tunable method."
        )

    # Lazy imports — we don't want to drag torch in just for `list_methods()`.
    from TALENT.model.utils import get_device, set_seeds, tune_hyper_parameters

    args.device = get_device(getattr(args, "device", None), gpu=getattr(args, "gpu", None))

    if is_regression and not spec.supports_regression:
        raise ValueError(
            f"Method {model_type!r} does not support regression. "
            f"Use a method where supports_regression is True."
        )
    if (not is_regression) and not spec.supports_classification:
        raise ValueError(
            f"Method {model_type!r} does not support classification. "
            f"Use a method where supports_classification is True."
        )

    method_cls = spec.get_class()
    if train_only and not getattr(method_cls, "supports_train_only", False):
        raise ValueError(f"{model_type} requires validation rows; use a positive val_fraction")
    from TALENT.benchmark.measurement import elapsed_call, measuring, timed_call

    thresholds = {}
    if decision_threshold is not None:
        if info.get("task_type") != "binclass" or spec.output_type == OutputType.CLASS_LABELS:
            raise ValueError("decision_threshold requires a probabilistic binary classifier")
        seeds = list(range(args.seed_num)) if args.seed_num > 1 else [args.seed]
        thresholds = (decision_threshold if isinstance(decision_threshold, dict)
                      else dict.fromkeys(seeds, decision_threshold))
        if set(thresholds) != set(seeds) or any(
            isinstance(v, bool) or not isinstance(v, Real) or not 0 <= v <= 1
            for v in thresholds.values()
        ):
            raise ValueError("supply one decision threshold in [0, 1] for each run seed")

    measurements = {"tuning_seconds": None, "seeds": []} if measure else {}

    # Optional HPO. The current `tune_hyper_parameters` mutates args.config.
    if args.tune and spec.supports_hpo:
        if not isinstance(args.tune_metric, Scorer) and not (_benchmark_search or {}).get("score_candidate"):
            assert_tune_metric_supported(model_type, args)
        # Load opt_space — required by tune_hyper_parameters
        _, opt_space = _try_load_method_config(model_type)
        if not opt_space:
            raise FileNotFoundError(
                f"opt_space config for {model_type!r} not found in packaged configs."
            )
        with measuring(args.device, measure) as meter:
            args = timed_call("tuning_seconds", tune_hyper_parameters, args, opt_space, train_val_data,
                              info, **(_benchmark_search or {}))
            if meter is not None:
                measurements["tuning_seconds"] = meter.data["tuning_seconds"]

    if isinstance(args.tune_metric, Scorer):
        args.tune_metric = None  # Candidate scoring is external to the adapter.

    # Share probability conversion and optional threshold tuning with the CLI.
    from TALENT.model.lib.evaluation import evaluate

    per_seed: List[Dict[str, Any]] = []
    last_predictions: Optional[np.ndarray] = None
    last_metric_names: Tuple[str, ...] = ()
    last_predict_proba: Optional[np.ndarray] = None
    last_predict_labels: Optional[np.ndarray] = None
    last_threshold: Optional[float] = None
    fit_times: List[float] = []
    predict_times: List[float] = []
    method = None

    initial_seed = args.seed
    for s in range(args.seed_num):
        args.seed = s if args.seed_num > 1 else initial_seed
        set_seeds(args.seed)
        if verbose:
            print(f"[TALENT.api.run] seed={args.seed} method={model_type}")

        with measuring(args.device, measure) as meter:
            method = timed_call("init_seconds", method_cls, args, is_regression)
            _, fit_time = elapsed_call("fit_seconds", args.device, method.fit, train_val_data, info)
            eval_result = evaluate(
                method, train_val_data, test_data, info,
                model_name=args.evaluate_option,
                output_type=spec.output_type,
                tune_threshold=tune_threshold,
                threshold_metric=threshold_metric,
                decision_threshold=thresholds.get(args.seed),
                return_validation_predictions=return_validation_predictions,
                scoring=scoring,
            )
            if meter is not None:
                meter.data["train_rows"] = len(train_val_data[2]["train"])
                meter.data["validation_rows"] = len(train_val_data[2].get("val", ()))
                meter.data["validation_predict_seconds"] = eval_result["validation_predict_time"]
                meter.finish(method, spec, len(test_data[2]["test"]), hash_checkpoint)
                measurements["seeds"].append(meter.data)
        vl = eval_result["loss"]
        vres = eval_result["metrics"]
        metric_names = eval_result["metric_names"]
        preds = eval_result["predictions"]

        # Coerce raw predictions to numpy (predict_proba / labels are already numpy).
        if hasattr(preds, "detach"):
            preds = preds.detach().cpu().numpy()
        preds = np.asarray(preds)

        predict_time = eval_result["predict_time"]
        fit_times.append(float(fit_time))
        predict_times.append(predict_time)

        per_seed.append({
            "seed": args.seed,
            "loss": float(vl) if vl == vl else float("nan"),  # NaN-safe
            "metrics": tuple(float(x) for x in vres),
            "metric_names": tuple(metric_names),
            "fit_time": float(fit_time),
            "predict_time": predict_time,
            "validation_predict_time": eval_result["validation_predict_time"],
            "query_rows": len(test_data[2]["test"]),
            "predictions": preds,
            "predict_proba": eval_result["predict_proba"],
            "predict_labels": eval_result["predict_labels"],
            "threshold": eval_result["threshold"],
        })
        if return_validation_predictions:
            per_seed[-1].update(
                validation_predictions=eval_result["validation_predictions"],
                validation_predict_proba=eval_result["validation_predict_proba"],
                validation_rows=len(train_val_data[2]["val"]),
            )
        last_predictions = preds
        last_metric_names = tuple(metric_names)
        last_predict_proba = eval_result["predict_proba"]
        last_predict_labels = eval_result["predict_labels"]
        last_threshold = eval_result["threshold"]

    # Aggregate
    if args.seed_num > 1:
        loss_mean, loss_std, m_mean, m_std = _aggregate_metrics(per_seed, last_metric_names)
    else:
        loss_mean = per_seed[0]["loss"]
        loss_std = 0.0
        m_mean = per_seed[0]["metrics"]
        m_std = tuple(0.0 for _ in last_metric_names)

    validation_times = [item["validation_predict_time"] for item in per_seed]
    result = RunResult(
        predictions=last_predictions,
        validation_predictions=per_seed[-1].get("validation_predictions"),
        validation_predict_proba=per_seed[-1].get("validation_predict_proba"),
        predict_proba=last_predict_proba,
        predict_labels=last_predict_labels,
        threshold=last_threshold,
        loss=per_seed[-1]["loss"],
        metrics=per_seed[-1]["metrics"],
        metric_names=last_metric_names,
        fit_time=float(np.mean(fit_times)) if fit_times else 0.0,
        predict_time=float(np.mean(predict_times)) if predict_times else 0.0,
        validation_predict_time=(float(np.mean(validation_times))
                                 if all(t is not None for t in validation_times) else None),
        hpo_time=args.hpo_time if args.tune else 0.0,
        loss_mean=loss_mean,
        loss_std=loss_std,
        metrics_mean=m_mean,
        metrics_std=m_std,
        per_seed=per_seed,
        method_type=model_type,
        fit_role=spec.fit_role,
        measurements=measurements,
        config=getattr(args, "config", {}) or {},
        save_path=getattr(args, "save_path", None),
        provenance={
            "method": model_type,
            **({"holdout_indices": holdout_indices} if holdout_indices else {}),
            "configured_device": str(args.device),
            "backend_distribution": spec.backend_distribution,
            "backend_version": spec.backend_version(),
            "checkpoint": getattr(method, "resolved_checkpoint", None),
            **({"fitted_n_estimators": count}
               if (count := getattr(method, "fitted_n_estimators", None)) is not None else {}),
            **({"checkpoint_members": members}
               if (members := getattr(method, "resolved_checkpoint_members", None)) else {}),
            **{key: value for key in ("model_version", "checkpoint_repo", "checkpoint_revision")
               if isinstance(value := getattr(method, "resolved_" + key, None), str)},
        },
    )
    if return_method:
        result.method = method  # type: ignore[attr-defined]
    return result


# ----------------------------------------------------------------------------
#  Convenience entry points
# ----------------------------------------------------------------------------

def run_from_dataset(
    model_type: str,
    dataset: str,
    dataset_path: str = "./data",
    **kwargs,
) -> RunResult:
    """Load a dataset from disk via :func:`TALENT.model.lib.data.get_dataset`
    and run a method on it. Thin wrapper for the common case.
    """
    from TALENT.model.lib.data import get_dataset
    train_val_data, test_data, info = get_dataset(dataset, dataset_path)
    return run(model_type, train_val_data, test_data, info,
               dataset=dataset, dataset_path=dataset_path, **kwargs)


def __getattr__(name):
    if name in {"CrossValidationResult", "cross_validate", "cross_validate_from_dataset", "make_folds"}:
        from TALENT import benchmark
        value = getattr(benchmark, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()).union(__all__))


__all__ = [
    # Result type
    "RunResult",
    "CrossValidationResult",
    # Args / runner
    "build_args",
    "run",
    "run_from_dataset",
    "cross_validate",
    "cross_validate_from_dataset",
    "make_folds",
    # Registry surface (re-exported for convenience)
    "MethodSpec",
    "METHOD_REGISTRY",
    "Architecture",
    "Hardware",
    "OutputType",
    "get_method_spec",
    "get_method_class",
    "list_methods",
    "deep_method_names",
    "classical_method_names",
    "all_method_names",
]

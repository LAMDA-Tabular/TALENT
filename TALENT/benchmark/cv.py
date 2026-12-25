"""Cross-validation using the same adapters, evaluator and row manifests as a single run."""

import os
from copy import deepcopy
from dataclasses import dataclass, field
from functools import partial
from itertools import chain
from numbers import Integral
from time import perf_counter

import numpy as np

from .scoring import Scorer, _task_classes
from .splits import BenchmarkSplit, _ids, _row_metadata, _split_development, _unit_codes, _unit_index


def _fold_count(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 2:
        raise ValueError(f"{name} must be an integer of at least two")


def _shuffled_partitions(units, cv, seed, labels):
    from sklearn.model_selection import KFold, StratifiedKFold

    if labels is None:
        return KFold(cv, shuffle=True, random_state=seed).split(units)
    return StratifiedKFold(cv, shuffle=True, random_state=seed).split(units, labels)


def iter_shuffled_fold_indices(n_rows, *, cv=5, val_fraction=0.2, seed=0,
                              stratify=None, vary_validation_seed=False):
    """Yield ordered train, validation and test indices for each shuffled fold."""
    _fold_count(cv, "cv")
    if vary_validation_seed and seed is None:
        raise ValueError("vary_validation_seed requires a fixed seed")
    labels = None if stratify is None else np.asarray(stratify)
    for number, (development, test) in enumerate(
        _shuffled_partitions(np.arange(n_rows), cv, seed, labels), start=1
    ):
        train, val = _split_development(
            development, val_fraction, seed + number if vary_validation_seed else seed, labels,
        )
        yield train, val, test


def make_folds(row_ids, *, cv=5, val_fraction=0.2, seed=0, stratify=None,
               groups=None, timestamps=None, gap=0, vary_validation_seed=False,
               val_limit=None, test_limit=None):
    """Build outer test folds, each with its own training and validation partition.

    Grouped folds split whole groups. Temporal folds expand forward through
    distinct timestamps. The gap counts timestamp blocks at both boundaries.
    Set vary_validation_seed=True to add the one-based fold number to the seed
    for each shuffled validation split. Outer test folds use the original seed.
    Set val_fraction=0 to use every development row for training. Optional
    row limits apply after each fold is partitioned.
    """
    from sklearn.model_selection import TimeSeriesSplit

    ids = np.asarray(_ids(row_ids, "dataset"), dtype=object)
    _fold_count(cv, "cv")
    if isinstance(val_fraction, (bool, np.bool_)) or not 0 <= val_fraction < 1:
        raise ValueError("val_fraction must be at least zero and less than one")
    if sum(x is not None for x in (groups, timestamps, stratify)) > 1:
        raise ValueError("choose one of stratify, groups or timestamps")
    if isinstance(gap, bool) or not isinstance(gap, Integral) or gap < 0 or (gap and timestamps is None):
        raise ValueError("gap must be a nonnegative integer and requires timestamps when positive")

    temporal = timestamps is not None
    codes = np.arange(len(ids))
    if temporal or groups is not None:
        codes = _unit_codes(timestamps if temporal else groups, len(ids), temporal)
    units = np.arange(codes.max() + 1)
    labels = None
    if temporal:
        strategy = "temporal"
        partitions = TimeSeriesSplit(n_splits=cv, gap=gap).split(units)
    elif stratify is not None:
        strategy = "random"
        labels = np.asarray(stratify)
        if labels.shape != ids.shape:
            raise ValueError("stratify requires one label per row")
        if np.unique(labels, return_counts=True)[1].min() < cv:
            raise ValueError("stratified CV requires at least cv rows in every class")
        partitions = _shuffled_partitions(units, cv, seed, labels)
    else:
        strategy = "group" if groups is not None else "random"
        partitions = _shuffled_partitions(units, cv, seed, labels)

    # Preserve both the unit order and the original order within tied units.
    ordered = np.argsort(codes, kind="stable")
    offsets = np.r_[0, np.cumsum(np.bincount(codes))]

    def members(selection):
        if not len(selection):
            return ()
        if temporal or groups is not None:
            selection = np.concatenate([ordered[offsets[u]:offsets[u + 1]] for u in selection])
        return tuple(ids[selection])

    if vary_validation_seed and seed is None and not temporal:
        raise ValueError("vary_validation_seed requires a fixed seed")

    limit_holdouts = val_limit is not None or test_limit is not None
    holdout_labels = _row_metadata(ids, labels) if limit_holdouts else None
    holdout_times = _row_metadata(ids, timestamps) if limit_holdouts else None
    folds = []
    for fold_number, (development, test) in enumerate(partitions, start=1):
        if temporal and val_fraction == 0:
            train, val = development, development[:0]
        elif temporal:
            boundary = len(development) - int(np.ceil(len(development) * val_fraction))
            if boundary <= gap:
                raise ValueError("temporal fold has too little training history for validation and gap")
            train, val = development[:boundary - gap], development[boundary:]
        else:
            validation_seed = seed + fold_number if vary_validation_seed else seed
            train, val = _split_development(development, val_fraction, validation_seed, labels)
        train_ids = members(train)
        split = BenchmarkSplit(train_ids, members(val), members(test), train_ids, strategy)
        if limit_holdouts:
            split = split.with_holdout_limits(
                val_limit=val_limit, test_limit=test_limit, stratify=holdout_labels,
                timestamps=holdout_times, seed=None if seed is None else seed + fold_number,
            )
        folds.append(split)
    return tuple(folds)


@dataclass
class CrossValidationResult:
    """One ordinary RunResult per outer fold, in the same order as its split."""

    splits: tuple
    results: tuple
    threshold_splits: tuple
    fold_seconds: tuple
    save_path: str
    hpo_splits: dict = field(default_factory=dict)

    @property
    def hpo_time(self):
        """Total HPO seconds across all outer folds and their threshold fits."""
        times = [result.hpo_time for result in self.results]
        return sum(times) if all(value is not None for value in times) else None

    @property
    def metrics_mean(self):
        """Equal-fold means of the seed-averaged metrics. Undefined values propagate."""
        scores = np.mean([result.metrics_mean for result in self.results], axis=0)
        return dict(zip(self.results[0].metric_names, scores.tolist()))

    def out_of_fold(self, field="predictions"):
        """Return scored row IDs and last-seed outputs in matching fold order."""
        if field not in ("predictions", "predict_proba", "predict_labels"):
            raise ValueError("choose predictions, predict_proba or predict_labels")
        values = [getattr(result, field) for result in self.results]
        if any(value is None for value in values):
            raise ValueError(f"{field} unavailable for this method and task")
        return tuple(key for split in self.splits for key in split.test), np.concatenate(values)


def _score_folds(trial, args, config, *, method, folds, data, metric):
    """Evaluate a single sampled configuration on every held-out HPO fold."""
    args.config = config
    scorer = metric if isinstance(metric, Scorer) else None
    if scorer is not None:
        args.tune_metric = None
    trial.set_user_attr("fold_ids", [part.split_id for part in folds])
    scores = []
    for index, part in enumerate(folds):
        run = part.run(method, *data, args=deepcopy(args), tune=False, seed_num=1,
                       tune_threshold=False, allow_extra_rows=True, scoring=scorer,
                       save_path=os.path.join(args.save_path, str(index)))
        value = float(run.metrics[run.metric_names.index(scorer.name if scorer is not None else metric)])
        if not np.isfinite(value):
            raise ValueError(f"Undefined {metric} on HPO fold {index}")
        scores.append(value)
        trial.report(value, step=index)
    return float(np.mean(scores))


def cross_validate(method, row_ids, N, C, y, info, *, cv=5, split_seed=0, val_fraction=0.2,
                   groups=None, timestamps=None, gap=0, threshold_cv=None, hpo_cv=None,
                   save_path=None, resume_dir=None, resume_key=None,
                   vary_validation_seed=False, val_limit=None, test_limit=None, **options):
    """Evaluate one method with TALENT.run on disjoint outer test folds.

    Classification uses stratification for ordinary shuffled folds. Supply
    groups or timestamps to preserve their boundaries at every level. Optional
    threshold_cv selects a binary threshold per seed from inner out-of-fold
    probabilities. With tune=True, hpo_cv evaluates each sampled configuration
    on held-out inner folds. Each candidate fit has its own validation data
    for early stopping. Use resume_dir for durable fold results and Optuna
    history. Repeat the same call to continue an interrupted benchmark.
    resume_key can identify external data or model revisions. Set
    vary_validation_seed=True to offset the seed for each shuffled validation fold.
    val_limit and test_limit cap the outer holdouts. Nested plans use the
    retained development rows and score their own full holdouts.
    """
    from TALENT import get_method_spec
    from TALENT.model.method_registry import OutputType
    from TALENT.model.lib.tuning_metric import validate_tune_metric
    from .checkpoint import run_directory, run_identity

    spec = get_method_spec(method)
    if val_fraction == 0 and (threshold_cv is not None or hpo_cv is not None):
        raise ValueError("Nested threshold or hyperparameter selection requires a validation split")
    ids = _ids(row_ids, "dataset")
    labels = np.asarray(y)
    if labels.shape == (len(ids), 1):
        labels = labels[:, 0]
    if labels.shape != (len(ids),):
        raise ValueError("provide one target per row ID")
    classes = _task_classes(info.get("task_type"), labels)
    classification = classes is not None
    # Include the effective policy in the resume identity. Requesting inner
    # threshold folds is itself an explicit opt-in.
    options.setdefault("tune_threshold", threshold_cv is not None)
    if threshold_cv is not None:
        from TALENT.model.lib.threshold import resolve_threshold_metric

        _fold_count(threshold_cv, "threshold_cv")
        if (info["task_type"] != "binclass" or spec.output_type == OutputType.CLASS_LABELS
                or not options["tune_threshold"] or options.get("decision_threshold") is not None):
            raise ValueError("threshold_cv requires binary probability predictions and threshold tuning")
        resolve_threshold_metric(options.get("threshold_metric", "f1"))

    positions = {key: i for i, key in enumerate(ids)}
    groups = None if groups is None else _unit_index(groups).to_numpy()
    timestamps = None if timestamps is None else _unit_index(timestamps).to_numpy()

    def plan(indices, count, **holdout_limits):
        return make_folds(
            [ids[i] for i in indices], cv=count, seed=split_seed, val_fraction=val_fraction, gap=gap,
            stratify=labels[indices] if classification and groups is None and timestamps is None else None,
            vary_validation_seed=vary_validation_seed, groups=None if groups is None else groups[indices],
            timestamps=None if timestamps is None else timestamps[indices], **holdout_limits,
        )

    if N is None and C is None:
        raise ValueError("provide numerical or categorical features")
    for values in (N, C, groups, timestamps):
        if values is not None and len(values) != len(ids):
            raise ValueError("features, groups and timestamps must align with row IDs")
    folds = plan(np.arange(len(ids)), cv, val_limit=val_limit, test_limit=test_limit)
    nested = []
    for outer in folds:
        inner = ()
        if threshold_cv is not None:
            dev = [positions[key] for key in outer.train + outer.val]
            inner = plan(dev, threshold_cv)
        nested.append(inner)

    args = options.get("args")
    tune = options.get("tune")
    tune = getattr(args, "tune", False) if tune is None else tune
    if val_fraction == 0 and tune:
        raise ValueError("Hyperparameter tuning requires a validation partition")
    search_folds = {}
    if hpo_cv is not None:
        _fold_count(hpo_cv, "hpo_cv")
        if not tune or not spec.supports_hpo:
            raise ValueError("hpo_cv requires tune=True and a tunable method")
        for split in chain(folds, chain.from_iterable(nested)):
            dev = [positions[key] for key in split.train + split.val]
            search_folds[split.split_id] = plan(dev, hpo_cv)
    if resume_dir is not None and (options.get("return_method") or save_path is not None):
        raise ValueError("resume_dir owns its output directory and supports prediction results only")
    if resume_key is not None and resume_dir is None:
        raise ValueError("resume_key requires resume_dir")
    if resume_dir is not None and split_seed is None and timestamps is None:
        raise ValueError("resumable shuffled CV requires a fixed split_seed")
    metric = options.get("tune_metric") or getattr(args, "tune_metric", None)
    if resume_dir is not None and resume_key is None and any(
        isinstance(scorer, Scorer) for scorer in (metric, options.get("threshold_metric"), options.get("scoring"))
    ):
        raise ValueError("Set resume_key to a version for your custom scoring functions when resuming CV")
    objective = validate_tune_metric(metric, is_regression=not classification) if tune else None

    for split in chain(folds, chain.from_iterable(nested), chain.from_iterable(search_folds.values())):
        if classification:
            known = np.unique(labels[[positions[key] for key in split.train]])
            if not np.array_equal(known, classes):
                raise ValueError("a training fold lacks a class; change the split sizes or history")
        if objective == "AUC":
            val_classes = np.unique(labels[[positions[key] for key in split.val]])
            if not np.array_equal(val_classes, classes):
                raise ValueError("AUC tuning requires all classes in every validation fold")
        if objective == "R2" and len(split.val) < 2:
            raise ValueError("R2 tuning requires at least two rows in every validation fold")

    for split in chain.from_iterable(search_folds.values()):
        if objective == "AUC" and len(np.unique(labels[[positions[k] for k in split.test]])) != len(classes):
            raise ValueError("AUC tuning requires all classes in each HPO scoring fold")
        if objective == "R2" and len(split.test) < 2:
            raise ValueError("R2 tuning requires at least two rows in each HPO scoring fold")

    parent = save_path if save_path is not None else getattr(args, "save_path", None)
    persistent = resume_dir is not None

    def identity(root):
        partitions = [s.split_id for s in chain(folds, chain.from_iterable(nested),
                                                chain.from_iterable(search_folds.values()))]
        return run_identity(spec, (ids, N, C, labels, info, groups, timestamps),
                            (cv, split_seed, val_fraction, gap, threshold_cv, hpo_cv, resume_key, partitions),
                            options, root)

    def fit(split, directory, overrides):
        recovery = {}
        kwargs = {**options, **overrides}
        if kwargs.get("args") is not None:
            kwargs["args"] = deepcopy(kwargs["args"])
        if tune and (persistent or hpo_cv is not None):
            score = None
            if hpo_cv is not None:
                metric_name = objective or ("Accuracy" if classification else
                                             ("RMSE" if spec.architecture.value == "classical" else "MAE"))
                score = partial(_score_folds, method=method, folds=search_folds[split.split_id],
                                data=(ids, N, C, labels, info), metric=metric_name)
            kwargs["_benchmark_search"] = {"score_candidate": score, "persist": persistent,
                                           "recovery": recovery}
            if hpo_cv is not None:
                kwargs["_benchmark_search"]["min_train_rows"] = min(
                    len(fold.context) for fold in search_folds[split.split_id]
                )
        result = split.run(method, ids, N, C, labels, info, save_path=str(directory),
                           allow_extra_rows=True, **kwargs)
        previous = recovery.get("trial_seconds", 0.0)
        if previous:
            result.hpo_time += previous
        if result.measurements and persistent and tune:
            result.measurements["recovered_trial_seconds"] = previous
        return result, previous

    with run_directory(method, parent, resume_dir, identity) as root:
        return _evaluate_folds(root, folds, nested, fit, persistent, labels, positions, classes,
                               options.get("threshold_metric", "f1"), search_folds)


def _evaluate_folds(root, folds, nested, fit, persistent, labels, positions, classes,
                    threshold_metric, search_folds):
    from TALENT.model.lib.threshold import tune_threshold
    from .checkpoint import load_result, save_result

    results, fold_seconds = [], []
    for i, (outer, inner) in enumerate(zip(folds, nested)):
        started = perf_counter()
        directory = root / f"fold-{i}"
        receipt = directory / "outer" / "result.npz"
        if persistent and receipt.exists():
            result, seconds = load_result(receipt, outer.split_id)
            results.append(result)
            fold_seconds.append(seconds)
            continue
        recovered_seconds = 0.0
        threshold_hpo_time = 0.0
        overrides = {}
        if inner:
            targets = []
            per_seed = {}
            for j, split in enumerate(inner):
                inner_dir = directory / f"inner-{j}"
                inner_receipt = inner_dir / "result.npz"
                if persistent and inner_receipt.exists():
                    run, seconds = load_result(inner_receipt, split.split_id)
                    recovered_seconds += seconds
                else:
                    inner_start = perf_counter()
                    run, previous = fit(split, inner_dir, {"tune_threshold": False, "return_method": False,
                                                     "scoring": None, "return_validation_predictions": False})
                    recovered_seconds += previous
                    if persistent:
                        save_result(inner_receipt, run, perf_counter() - inner_start + previous)
                targets.extend(labels[[positions[key] for key in split.test]] == classes[1])
                threshold_hpo_time += run.hpo_time
                for seed_run in run.per_seed:
                    proba = seed_run["predict_proba"]
                    if proba is None or proba.shape != (len(split.test), 2) or not np.isfinite(proba).all():
                        raise ValueError("inner threshold selection requires finite binary probabilities")
                    per_seed.setdefault(seed_run["seed"], []).append(proba[:, 1])
            if len(np.unique(targets)) < 2:
                raise ValueError("inner threshold predictions must represent both classes")
            overrides["decision_threshold"] = {
                seed: tune_threshold(targets, np.concatenate(scores), metric=threshold_metric)[0]
                for seed, scores in per_seed.items()
            }
        result, previous = fit(outer, directory / "outer", overrides)
        if inner:
            result.hpo_time += threshold_hpo_time
        results.append(result)
        seconds = perf_counter() - started + recovered_seconds + previous
        if persistent:
            save_result(receipt, results[-1], seconds)
        fold_seconds.append(seconds)
    return CrossValidationResult(folds, tuple(results), tuple(nested), tuple(fold_seconds),
                                 str(root), search_folds)


def cross_validate_from_dataset(method, dataset, dataset_path="./data", **options):
    """Cross-validate the original train and validation rows of a TALENT-format dataset."""
    from TALENT.model.lib.data import dataname_to_numpy

    numerical, categorical, targets, info = dataname_to_numpy(dataset, dataset_path, include_test=False)
    ids = [f"{part}/{i}" for part in ("train", "val") for i in range(len(targets[part]))]
    N, C, y = (None if values is None else np.concatenate((values["train"], values["val"]))
               for values in (numerical, categorical, targets))
    return cross_validate(method, ids, N, C, y, info, dataset=dataset, dataset_path=dataset_path,
                          **options)

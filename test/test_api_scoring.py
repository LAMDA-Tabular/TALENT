"""Regression tests for the public task, decision and export contracts."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import TALENT
from TALENT.model.lib.threshold import tune_threshold


class ThresholdTests(unittest.TestCase):
    def test_invalid_predictions_and_labels_are_not_silently_scored(self):
        for labels, probabilities in (
            ([0, 1], [np.nan, 0.8]),
            ([0, 1], [[0.8, 0.2], [-0.1, 1.1]]),
            ([0.9, 1.1], [0.2, 0.8]),
            ([0, 1], [0.2]),
            ([], []),
        ):
            with self.subTest(labels=labels, probabilities=probabilities):
                with self.assertRaises(ValueError):
                    tune_threshold(labels, probabilities)
        with self.assertRaisesRegex(ValueError, "n_thresholds"):
            tune_threshold([0, 1], [0.2, 0.8], n_thresholds=0)

    def test_no_positive_examples_do_not_force_the_lowest_threshold(self):
        for metric in ("f1", "precision", "recall"):
            with self.subTest(metric=metric):
                self.assertEqual(tune_threshold([0, 0], [0.2, 0.8], metric), (0.5, 0.0))
        # Accuracy can still distinguish thresholds on the same split.
        threshold, score = tune_threshold([0, 0], [0.2, 0.8], "accuracy")
        self.assertGreater(threshold, 0.8)
        self.assertEqual(score, 1.0)

    def test_zero_mass_is_invalid_but_zero_positive_probability_is_valid(self):
        from TALENT.model.lib.evaluation import standardize_predict_proba
        from TALENT.model.lib.threshold import InvalidProbabilityError
        from TALENT.model.method_registry import OutputType

        probabilities = OutputType.PROBABILITIES
        for row in ([[0., 0.]], [[0., 0., 0.]]):
            with self.assertRaises(InvalidProbabilityError):
                standardize_predict_proba(np.array(row), probabilities, False)
        with self.assertRaises(InvalidProbabilityError):
            tune_threshold([1, 0], [[0., 0.], [1., 0.]])
        for binary in ([0.], [[0.]], [[1., 0.]]):
            actual = standardize_predict_proba(np.array(binary), probabilities, False)
            np.testing.assert_array_equal(actual, [[1., 0.]])

    def test_threshold_uses_the_direction_of_the_scorer(self):
        cost = TALENT.Scorer("errors", lambda y, pred: np.sum(y != pred), "labels", False)
        p = np.array([0.1, 0.2, 0.3, 0.4])
        y = np.array([0, 0, 1, 1])
        threshold, errors = tune_threshold(y[:, None], np.column_stack([1 - p, p]), cost)
        self.assertEqual(errors, 0)
        self.assertEqual(threshold, tune_threshold(y, p, "accuracy")[0])
        np.testing.assert_array_equal(p >= threshold, y)


class PublicRunTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.x = np.arange(60.0).reshape(-1, 1)
        self.y = (self.x[:, 0] % 2).astype(int)
        self.info = {"task_type": "binclass", "n_num_features": 1, "n_cat_features": 0}
        self.train = ({"train": self.x[:36], "val": self.x[36:48]}, None,
                      {"train": self.y[:36], "val": self.y[36:48]})
        self.test = ({"test": self.x[48:]}, None, {"test": self.y[48:]})

    def test_strict_trials_require_a_validation_score_but_allow_zero(self):
        from TALENT.model.methods.base import Method

        def run(epochs):
            return TALENT.run("mlp", self.train, self.test, self.info, tune=True, n_trials=1,
                              seed_num=1, save_path=self.path, device="cpu", max_epoch=epochs,
                              evaluate_option="epoch-last", require_complete_trials=True)

        with self.assertRaisesRegex(ValueError, "max_epoch"):
            run(0)
        with patch.object(Method, "validate", return_value=None), self.assertRaisesRegex(RuntimeError, "0 of 1"):
            run(1)
        self.assertFalse(list(self.path.rglob("*tuned.json")))

        def zero_score(method, *args, **kwargs):
            method.trlog["best_res"] = 0.0

        with patch.object(Method, "validate", zero_score):
            self.assertEqual(len(run(1).predictions), len(self.y[48:]))

    def test_configured_bin_count_survives_replay_and_explicit_overrides(self):
        for method, section in (("LogReg", "fit"), ("mlp", "training")):
            config = {"model": {}, section: {"n_bins": 7}}
            args = TALENT.build_args(method, config=config, save_path=self.path)
            self.assertEqual((args.n_bins, args.config[section]["n_bins"]), (7, 7))
            args = TALENT.build_args(method, config=config, n_bins=4, save_path=self.path)
            self.assertEqual((args.n_bins, args.config[section]["n_bins"]), (4, 4))
            self.assertEqual(config[section]["n_bins"], 7)
        args = TALENT.build_args("LogReg", device="cpu", save_path=self.path, num_policy="Q_PLE")
        for overrides, expected in (({}, 7), ({"n_bins": 4}, 4)):
            run = TALENT.run("LogReg", self.train, self.test, self.info, args=args,
                             config={"model": {}, "fit": {"n_bins": 7}}, return_method=True,
                             tune_threshold=False, **overrides)
            self.assertEqual(run.method.n_bins, expected)
            self.assertEqual(run.config["fit"]["n_bins"], expected)

    def test_tuning_preserves_fixed_options_across_trials_and_replay(self):
        from TALENT.model.classical_methods.logreg import LogRegMethod

        space = {"LogReg": {"model": {"C": ["loguniform", 0.1, 1.]}}}
        options = {"model": {"C": 99., "class_weight": "balanced"}}
        seen = []
        construct = LogRegMethod.construct_model

        def record(method, model_config=None):
            construct(method, model_config)
            seen.append((method.model.C, method.model.class_weight))

        with patch("TALENT.api._try_load_method_config", return_value=({}, space)), patch.object(
            LogRegMethod, "construct_model", record
        ):
            args = TALENT.build_args("LogReg", device="cpu", save_path=self.path, config=options, seed_num=1)
            for kwargs in ({"args": args}, {"device": "cpu", "config": options}):
                run = TALENT.run("LogReg", self.train, self.test, self.info, tune=True,
                                 n_trials=2, save_path=self.path, tune_threshold=False, **kwargs)
                self.assertEqual(run.config["model"]["class_weight"], "balanced")
            # Two trials and one final fit, followed by one cached fit.
            self.assertEqual(len(seen), 4)
            self.assertTrue(all(0.1 <= c <= 1. and weight == "balanced" for c, weight in seen))

            weights = {0: 2, 1: 1}
            for _ in range(2):
                run = TALENT.run("LogReg", self.train, self.test, self.info, tune=True,
                                 config={"model": {"class_weight": weights}}, device="cpu",
                                 n_trials=1, save_path=self.path, tune_threshold=False)
                self.assertEqual(run.config["model"]["class_weight"], weights)
            # Changing the fixed weights starts a separate search. Replaying it
            # must preserve the integer class keys through the JSON round trip.
            self.assertEqual(len(seen), 7)
        self.assertEqual(options, {"model": {"C": 99., "class_weight": "balanced"}})

    def test_strict_tuning_rejects_partial_search_and_unverified_cache(self):
        from TALENT.model.classical_methods.logreg import LogRegMethod

        options = dict(tune=True, device="cpu", n_trials=2, seed_num=1, save_path=self.path)
        fit = LogRegMethod.fit
        attempts = []

        def fail_first(method, *args, **kwargs):
            attempts.append(True)
            if len(attempts) == 1:
                raise ValueError("unusable candidate")
            return fit(method, *args, **kwargs)

        with patch.object(LogRegMethod, "fit", fail_first):
            # The default accepts the one usable configuration and caches it.
            TALENT.run("LogReg", self.train, self.test, self.info, **options)
            self.assertEqual(len(attempts), 3)
            attempts.clear()
            with self.assertRaisesRegex(RuntimeError, "1 of 2"):
                TALENT.run("LogReg", self.train, self.test, self.info,
                           require_complete_trials=True, **options)
            self.assertEqual(len(attempts), 2)  # No refit on a partial search.
            TALENT.run("LogReg", self.train, self.test, self.info,
                       require_complete_trials=True, **options)
            self.assertEqual(len(attempts), 5)

    def test_strict_tuning_rejects_nonfinite_scores_and_early_stops(self):
        from TALENT.benchmark.study import optimize_candidates

        args = TALENT.build_args("LogReg", device="cpu", save_path=self.path,
                                 n_trials=2, require_complete_trials=True)

        def evaluate(trial, trial_args, config):
            if trial.number == 0:
                return float("inf")
            return 1.0

        def stop_early(trial, trial_args, config):
            trial.study.stop()
            return 1.0

        for score in (evaluate, stop_early):
            with self.subTest(score=score.__name__), self.assertRaisesRegex(RuntimeError, "1 of 2"):
                optimize_candidates(args, self.info, self.train, "maximize",
                                    lambda trial: {}, score, False, None)
        args.require_complete_trials = "False"
        with self.assertRaisesRegex(ValueError, "require_complete_trials"):
            optimize_candidates(args, self.info, self.train, "maximize",
                                lambda trial: {}, evaluate, False, None)

    def test_strict_tuning_resumes_only_the_missing_successes(self):
        from TALENT.benchmark.study import optimize_candidates

        args = TALENT.build_args("LogReg", device="cpu", save_path=self.path,
                                 n_trials=2, require_complete_trials=True)
        seen = []

        def evaluate(trial, trial_args, config):
            seen.append(trial.number)
            if trial.number == 0:
                raise ValueError("invalid candidate")
            return float(trial.number)

        def search():
            return optimize_candidates(args, self.info, self.train, "maximize",
                                       lambda trial: {"index": trial.number}, evaluate, True, {})

        with self.assertRaisesRegex(RuntimeError, "1 of 2"):
            search()
        self.assertEqual(search(), {"index": 2})
        self.assertEqual(search(), {"index": 2})
        self.assertEqual(seen, [0, 1, 2])

    def test_logreg_retuning_replaces_the_previous_penalty(self):
        from TALENT.model.classical_methods.logreg import LogRegMethod

        construct = LogRegMethod.construct_model
        seen = []

        def record(method, model_config=None):
            construct(method, model_config)
            seen.append((method.model.C, method.args.config["model"].get("penalty", "l2")))

        def search(model):
            seen.clear()
            with patch.object(LogRegMethod, "construct_model", record):
                result = TALENT.run("LogReg", self.train, self.test, self.info, config={"model": model},
                                    tune=True, retune=True, n_trials=3, device="cpu", save_path=self.path)
            self.assertEqual(result.config["model"]["class_weight"], "balanced")
            self.assertEqual(len(seen), 4)  # Three trials and a final refit.
            return seen[:3]

        # A previous winner must not change the seeded search's choice of regularization.
        expected = search({"class_weight": "balanced"})
        for penalty in (None, "l2"):
            with self.subTest(penalty=penalty):
                model = {"penalty": penalty, "class_weight": "balanced"}
                self.assertEqual(search(model), expected)
                self.assertEqual(model["penalty"], penalty)

    def test_numpy_class_weights_survive_tuning_and_cache_reuse(self):
        from sklearn.utils.class_weight import compute_class_weight

        labels = self.train[2]["train"]
        classes = np.unique(labels)
        weights = compute_class_weight("balanced", classes=classes, y=labels)
        supplied = dict(zip(classes, weights.astype(np.float32)))
        options = dict(config={"model": {"class_weight": supplied}}, tune=True, n_trials=2,
                       device="cpu", save_path=self.path)
        first = TALENT.run("LogReg", self.train, self.test, self.info, **options)
        with patch("optuna.create_study", side_effect=AssertionError("Expected a cache hit")):
            cached = TALENT.run("LogReg", self.train, self.test, self.info, **options)
        self.assertEqual(cached.hpo_time, 0)
        self.assertEqual(cached.config["model"]["class_weight"], supplied)
        self.assertIsInstance(next(iter(supplied)), np.integer)
        np.testing.assert_array_equal(first.predict_proba, cached.predict_proba)

    def test_api_honors_visible_gpu_unless_device_is_explicit(self):
        class DeviceSelected(Exception):
            pass

        def capture(args, is_regression):
            raise DeviceSelected(str(args.device))

        spec = TALENT.get_method_spec("LogReg")
        for cuda, options, expected in (
            (True, {"gpu": "1"}, "cuda:1"),
            (True, {"gpu": "1", "device": "cpu"}, "cpu"),
            (True, {"gpu": "cpu"}, "cpu"),
            (False, {"gpu": "1"}, "cpu"),
        ):
            with self.subTest(options=options, cuda=cuda), patch(
                "torch.cuda.is_available", return_value=cuda
            ), patch("TALENT.model.utils.set_seeds"), patch.object(
                type(spec), "get_class", return_value=capture
            ), self.assertRaisesRegex(DeviceSelected, expected):
                TALENT.run("LogReg", self.train, self.test, self.info, save_path=self.path, **options)

    def test_default_does_not_query_validation_or_tune(self):
        from TALENT.model.classical_methods.logreg import LogRegMethod

        predict = LogRegMethod.predict
        with patch.object(LogRegMethod, "predict", autospec=True, side_effect=predict) as calls:
            result = TALENT.run("LogReg", self.train, self.test, self.info,
                                save_path=self.path, device="cpu")
        self.assertEqual(calls.call_count, 1)
        self.assertIsNone(result.threshold)
        self.assertEqual(result.validation_predict_time, 0)
        np.testing.assert_array_equal(result.predict_labels, result.predict_proba.argmax(axis=1))

    def test_binary_default_accepts_train_only_and_fixed_threshold(self):
        train = ({"train": self.x[:36]}, None, {"train": self.y[:36]})
        options = dict(save_path=self.path, device="cpu")
        result = TALENT.run("LogReg", train, self.test, self.info, **options)
        self.assertIsNone(result.threshold)
        fixed = TALENT.run("LogReg", train, self.test, self.info, decision_threshold=0.9, **options)
        self.assertEqual(fixed.threshold, 0.9)
        np.testing.assert_array_equal(fixed.predict_labels, fixed.predict_proba[:, 1] >= 0.9)
        with self.assertRaisesRegex(ValueError, "requires validation"):
            TALENT.run("LogReg", train, self.test, self.info, tune_threshold=True, **options)

    def test_validation_predictions_do_not_enable_tuning(self):
        result = TALENT.run("LogReg", self.train, self.test, self.info, device="cpu",
                            save_path=self.path, return_validation_predictions=True)
        self.assertIsNone(result.threshold)
        self.assertEqual(len(result.validation_predict_proba), len(self.train[2]["val"]))
        np.testing.assert_array_equal(result.predict_labels, result.predict_proba.argmax(axis=1))

    def test_cv_threshold_selection_is_opt_in(self):
        data = ("LogReg", list(map(str, range(len(self.x)))), self.x, None, self.y, self.info)
        options = dict(cv=2, save_path=self.path, device="cpu")
        default = TALENT.cross_validate(*data, **options)
        self.assertTrue(all(r.threshold is None for r in default.results))
        nested = TALENT.cross_validate(*data, threshold_cv=2, **options)
        self.assertTrue(all(r.threshold is not None for r in nested.results))
        with self.assertRaisesRegex(ValueError, "threshold_cv requires"):
            TALENT.cross_validate(*data, threshold_cv=2, tune_threshold=False, **options)

    def test_typo_does_not_replace_threshold_selection_with_argmax(self):
        with self.assertRaisesRegex(ValueError, "f11"):
            TALENT.run("LogReg", self.train, self.test, self.info,
                       tune_threshold=True, threshold_metric="f11", save_path=self.path, device="cpu")
        with self.assertRaisesRegex(ValueError, "f11"):
            TALENT.cross_validate("LogReg", list(map(str, range(len(self.x)))), self.x, None,
                                  self.y, self.info, cv=2, threshold_cv=2, threshold_metric="f11",
                                  save_path=self.path, device="cpu")
        self.assertFalse(list(self.path.iterdir()))

    def test_invalid_task_metadata_is_rejected_before_fitting(self):
        for task, count, reason in (("multiclass", 2, "three classes"),
                                    ("binclass", 3, "two classes"),
                                    ("classification", 2, "task_type")):
            with self.subTest(task=task, count=count), self.assertRaisesRegex(ValueError, reason):
                self.y[:] = self.x[:, 0] % count
                TALENT.run("LogReg", self.train, self.test, dict(self.info, task_type=task),
                           save_path=self.path, device="cpu")
        self.assertFalse(list(self.path.iterdir()))

    def test_unrelated_validation_failure_still_warns_and_restores_test_state(self):
        from TALENT.model.classical_methods.logreg import LogRegMethod

        predict = LogRegMethod.predict

        def fail_on_validation(method, data, info, model_name):
            result = predict(method, data, info, model_name)
            if len(data[2]["test"]) == len(self.train[2]["val"]):
                raise ValueError("validation unavailable")
            return result

        test = ({"test": self.x[50:]}, None, {"test": self.y[50:]})
        with patch.object(LogRegMethod, "predict", fail_on_validation):
            with self.assertWarnsRegex(UserWarning, "falling back to argmax"):
                result = TALENT.run("LogReg", self.train, test, self.info, device="cpu",
                                    tune_threshold=True, return_method=True, save_path=self.path)
        self.assertIsNone(result.threshold)
        np.testing.assert_array_equal(result.method.y_test, test[2]["test"])
        np.testing.assert_array_equal(result.predict_labels, result.predict_proba.argmax(axis=1))

    def test_summary_handles_path_and_undefined_loss_without_changing_results(self):
        result = TALENT.run("LogReg", self.train, self.test, self.info, device="cpu",
                            save_path=self.path, measure=True, seed_num=2)
        summary = json.loads(json.dumps(result.to_dict(), allow_nan=False))
        self.assertEqual(summary["save_path"], str(self.path))
        self.assertIsNone(summary["loss"])
        self.assertTrue(np.isnan(result.loss))
        self.assertNotIn("predictions", summary)
        self.assertAlmostEqual(summary["metrics"]["CalibrationBias"],
                               self.y[48:].mean() - result.predict_proba[:, 1].mean())
        for key in ("fit", "predict", "validation_predict"):
            self.assertEqual(summary[key + "_time"],
                             np.mean([s[key + "_seconds"] for s in result.measurements["seeds"]]))


class ValidationPredictionTests(unittest.TestCase):
    def run_limix(self, *, changed_on=None, invalid_probability=None, strict=True, **options):
        x = np.arange(80.0).reshape(-1, 1)
        y = (x[:, 0] % 2).astype(int)
        train = ({"train": x[:50], "val": x[50:70]}, None, {"train": y[:50], "val": y[50:70]})
        test = ({"test": x[70:]}, None, {"test": y[70:]})
        info = dict(task_type="binclass", n_num_features=1, n_cat_features=0)

        class Predictor:
            def __init__(self, **kwargs):
                self.cuda_pipeline_fallback_audit = []
                self.polynomial_interaction_runtime_retry_audit = []
                self.svd_runtime_retry_audit = []

            def predict(self, support, labels, query, task_type):
                if len(query) == changed_on:
                    self.cuda_pipeline_fallback_audit.append("fallback")
                p = np.where(query[:, 0] % 2 == 1, 0.4, 0.2)
                if len(query) == 20 and invalid_probability is not None:
                    p[0] = invalid_probability
                return np.column_stack((1 - p, p))

        backend = SimpleNamespace(__name__="ldm_limix.inference.predictor", LimiXPredictor=Predictor)
        config = dict(model={}, training={}, general=dict(
            model_path=__file__, inference_config=__file__, require_full_ensemble=strict,
        ))
        with tempfile.TemporaryDirectory() as path, patch(
            "TALENT.model.methods.limix_v2._predictor_module", return_value=backend
        ):
            return TALENT.run("limix_v2", train, test, info, config=config, device="cpu",
                              save_path=path, **options)

    def test_default_f1_tunes_threshold_when_ensemble_is_allowed(self):
        default = self.run_limix(changed_on=20)
        self.assertIsNone(default.threshold)
        self.assertEqual(dict(zip(default.metric_names, default.metrics))["Accuracy"], 0.5)
        for result in (self.run_limix(tune_threshold=True),
                       self.run_limix(changed_on=20, strict=False, tune_threshold=True)):
            self.assertTrue(0.2 < result.threshold < 0.4)
            self.assertEqual(dict(zip(result.metric_names, result.metrics))["Accuracy"], 1.0)

    def test_strict_ensemble_rejects_changes_on_test_or_validation(self):
        for size in (10, 20):
            with self.subTest(rows=size), self.assertRaisesRegex(RuntimeError, "changed its ensemble"):
                self.run_limix(changed_on=size, tune_threshold=True)

    def test_default_f1_rejects_invalid_validation_probabilities(self):
        for value in (np.nan, np.inf, -0.1, 1.1):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite probabilities"):
                self.run_limix(invalid_probability=value, strict=False, tune_threshold=True)

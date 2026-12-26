import tempfile
import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import optuna

import TALENT
from TALENT.api import _try_load_method_config
from TALENT.model.lib.data import data_enc_process, data_nan_process, num_enc_process
from TALENT.model.utils import tune_hyper_parameters


class PreprocessingTests(unittest.TestCase):
    def test_validation_only_imputation_reuses_fitted_training_values(self):
        for policy, category in [("new", "___null___"), ("most_frequent", "b")]:
            _, _, fills, imputer, token = data_nan_process(
                {"train": np.array([1., 3., 5.])}, {"train": np.array(["a", "b", "b"])},
                "mean", policy,
            )
            held_out = np.array([np.nan, 99.])
            numeric, categorical, *_ = data_nan_process(
                {"val": held_out}, {"val": np.array(["", "a"])},
                "mean", policy, fills, imputer, token,
            )
            np.testing.assert_array_equal(numeric["val"], [[3.], [99.]])
            np.testing.assert_array_equal(categorical["val"], [[category], ["a"]])
            self.assertTrue(np.isnan(held_out[0]))

    def test_nullable_categories_use_the_training_imputer(self):
        import pandas as pd

        values = np.array(["a", "a", pd.NA, "<NA>"], dtype=object)
        for policy, expected in (("most_frequent", "a"), ("new", "___null___")):
            _, train, _, imputer, token = data_nan_process(None, {"train": values}, "mean", policy)
            _, test, *_ = data_nan_process(None, {"test": values[2:, None]}, "mean", policy,
                                           imputer=imputer, cat_new_value=token)
            self.assertEqual(train["train"][2, 0], expected)
            self.assertEqual(test["test"][:, 0].tolist(), [expected, "<NA>"])
            self.assertIs(values[2], pd.NA)

    def test_unknown_categories_use_training_modes_across_held_out_splits(self):
        splits = {
            "train": np.array([["a", "y"], ["b", "x"], ["b", "x"]]),
            "val": np.array([["?", "y"], ["a", "?"]]),
            "test": np.array([["?", "?"], ["a", "x"]]),
        }
        _, codes, encoder, modes, _ = data_enc_process(None, splits, "indices")
        self.assertEqual(modes, [1, 0])
        np.testing.assert_array_equal(codes["val"], [[1, 1], [0, 0]])
        np.testing.assert_array_equal(codes["test"], [[1, 0], [0, 0]])
        for part in ("val", "test"):
            _, reused, *_ = data_enc_process(
                None, {part: splits[part]}, "indices", ord_encoder=encoder, mode_values=modes
            )
            np.testing.assert_array_equal(reused[part], codes[part])

    def test_unknown_numeric_policy_does_not_silently_skip_encoding(self):
        with self.assertRaisesRegex(ValueError, "numerical encoding policy"):
            num_enc_process({"train": np.arange(10).reshape(-1, 1)}, "Q_PL")


class BinSearchTests(unittest.TestCase):
    def test_nested_logreg_bins_fit_both_inner_training_folds(self):
        x = np.arange(80.0).reshape(-1, 1)
        y = (x[:, 0] % 2).astype(int)
        info = dict(task_type="binclass", n_num_features=1, n_cat_features=0)
        bounds = []
        suggest_int = optuna.trial.Trial.suggest_int

        def record(trial, name, low, high, **kwargs):
            if name == "n_bins":
                bounds.append(high)
            return suggest_int(trial, name, low, high, **kwargs)

        with tempfile.TemporaryDirectory() as path, patch.object(optuna.trial.Trial, "suggest_int", record):
            TALENT.cross_validate(
                "LogReg", list(map(str, range(len(y)))), x, None, y, info,
                cv=2, hpo_cv=2, tune=True, n_trials=1, num_policy="Q_PLE",
                tune_threshold=False, device="cpu", save_path=path,
            )
        # Each outer training partition has 32 rows, each inner context only 16.
        self.assertEqual(bounds, [15, 15])

    def sample(self, outer_rows, inner_rows, *, numeric=True, bounds=None):
        _, spaces = _try_load_method_config("knn")
        if bounds:
            spaces["knn"]["fit"]["n_bins"] = ["int", *bounds]
        original = deepcopy(spaces)
        train = np.arange(outer_rows, dtype=float).reshape(-1, 1)
        data = ({"train": train} if numeric else None, None, {"train": np.arange(outer_rows)})
        trial = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0)).ask()

        def capture(args, info, data, direction, sample, *rest):
            return sample(trial)

        with tempfile.TemporaryDirectory() as path, patch(
            "TALENT.benchmark.study.optimize_candidates", capture
        ):
            args = TALENT.build_args("knn", save_path=path, device="cpu", num_policy="Q_PLE")
            tune_hyper_parameters(
                args, spaces, data, {"task_type": "binclass"},
                score_candidate=lambda *_: 0.0, min_train_rows=inner_rows,
            )
        self.assertEqual(spaces, original)
        return trial.distributions

    def test_upper_bound_is_valid_for_every_training_partition(self):
        for outer, inner, expected in [(17, None, 16), (17, 8, 7), (17, 3, 2), (512, 300, 256)]:
            space = self.sample(outer, inner)
            self.assertEqual(space["n_bins"].high, expected)
            rows = min(outer, inner or outer)
            features = {"train": np.arange(rows, dtype=float).reshape(-1, 1)}
            encoded, _ = num_enc_process(features, "Q_PLE", n_bins=space["n_bins"].high)
            self.assertEqual(encoded["train"].shape[0], rows)

    def test_smaller_user_range_and_inactive_encoding(self):
        space = self.sample(17, 8, bounds=(3, 5))
        self.assertEqual((space["n_bins"].low, space["n_bins"].high), (3, 5))
        self.assertNotIn("n_bins", self.sample(17, 2, numeric=False))

    def test_impossible_bin_range_fails_before_optimization(self):
        with self.assertRaisesRegex(ValueError, "n_bins"):
            self.sample(17, 2)
        with self.assertRaisesRegex(ValueError, "n_bins"):
            self.sample(17, 8, bounds=(8, 15))

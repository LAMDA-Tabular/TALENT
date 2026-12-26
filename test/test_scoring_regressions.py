"""Regression checks for scoring, search spaces and the example plots."""

import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd


class EvaluationTests(unittest.TestCase):
    def test_numeric_strings_are_standardised_from_training_rows(self):
        from TALENT.model.lib.data import data_label_process

        y, _, _ = data_label_process({"train": np.array(["1", "3"]), "val": np.array(["5"])}, True)
        np.testing.assert_array_equal(y["train"], [-1., 1.])
        np.testing.assert_array_equal(y["val"], [3.])

    def test_invalid_confidences_do_not_look_perfectly_calibrated(self):
        from TALENT.model.lib.calibration import expected_calibration_error

        for probabilities in ([[np.nan, np.nan]], [[0., 0.]], [[-1., 2.]]):
            with self.assertRaises(ValueError):
                expected_calibration_error([0], probabilities)
        self.assertAlmostEqual(expected_calibration_error([1], [.8]), .2)

    def test_search_parameters_use_the_requested_step_and_label(self):
        import optuna
        from TALENT.model.utils import sample_parameters, tune_hyper_parameters

        with self.assertRaisesRegex(ValueError, "does not support HPO"):
            tune_hyper_parameters(SimpleNamespace(model_type="tabpfn_v2"), {}, None, {})
        trial = optuna.trial.FixedTrial({"d_token": 32, "d_hidden_factor": 2.})
        result = sample_parameters(
            trial, {"d_token": ["$d_token", 16, 48], "d_hidden_factor": ["$d_hidden_factor", 1., 4.]},
            {"model": {"n_heads": 4, "activation": "relu"}},
        )
        self.assertEqual(result, {"d_token": 32, "d_hidden_factor": 2.})
        self.assertEqual(trial.distributions["d_token"].step, 4)

    @unittest.skipUnless(importlib.util.find_spec("networkx") and importlib.util.find_spec("matplotlib"),
                         "example plots require matplotlib and networkx")
    def test_cd_preserves_first_method_and_pairs_by_dataset(self):
        from visualization.critical_difference import classification_scores, wilcoxon_holm

        scores = pd.DataFrame({"Dataset": list("abcdef"), "first": np.arange(6),
                               "second": np.arange(6) + 1, "modernNCA": np.arange(6) + 2})
        data = classification_scores(scores)
        p, ranks, count = wilcoxon_holm(df_perf=data)
        self.assertEqual(ranks.to_dict(), {"first": 3., "second": 2., "MNCA": 1.})
        self.assertEqual(count, 6)
        other, _, _ = wilcoxon_holm(df_perf=data.sample(frac=1, random_state=5))
        self.assertEqual(p, other)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "example plots require matplotlib")
    def test_elo_single_match_and_mixed_numeric_ranks(self):
        from visualization.average_rank import calculate_ranks_for_each_dataset
        from visualization.elo import calculate_elo_scores_with_missing_values

        scores = pd.DataFrame({"a": [1], "b": [0.5]})
        ratings = calculate_elo_scores_with_missing_values(scores)
        self.assertEqual(ratings, {"a": 1516., "b": 1484.})
        with patch("pandas.read_excel", return_value=scores):
            ranks = calculate_ranks_for_each_dataset("loss.xlsx")
        self.assertEqual(ranks.iloc[0].to_dict(), {"a": 2., "b": 1.})

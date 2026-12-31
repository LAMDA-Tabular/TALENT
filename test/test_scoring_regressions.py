"""Regression checks for scoring, search spaces and the example plots."""

import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd


class EvaluationTests(unittest.TestCase):
    def test_half_precision_calibration_accepts_only_roundoff(self):
        from TALENT.model.lib.calibration import brier_score, expected_calibration_error

        p = np.array([[.9, .1], [.25, .75]], dtype=np.float16)
        original = p.copy()
        reference = p.astype(np.float64)
        reference /= reference.sum(axis=1, keepdims=True)
        for metric in (brier_score, expected_calibration_error):
            self.assertAlmostEqual(metric([0, 1], p), metric([0, 1], reference))
            for bad in ([.8, .19], [1.001, -.001], [0., 0.], [np.nan, .5], [.2, np.inf]):
                with self.subTest(metric=metric.__name__, bad=bad), self.assertRaises(ValueError):
                    metric([0], np.array([bad], dtype=np.float16))
            with self.assertRaises(ValueError):
                metric([0, 1], p.astype(np.float32))
        np.testing.assert_array_equal(p, original)

    def test_half_precision_logits_reach_calibration_metrics(self):
        from TALENT.model.methods.base import Method
        from TALENT.model.utils import check_softmax

        model = SimpleNamespace(args=SimpleNamespace(model_type="mlp"), is_binclass=True, is_regression=False)
        p = np.array([[.9, .1], [.25, .75]], dtype=np.float16)
        y = np.array([0, 1])
        info = {"classes": np.array([0, 1])}
        logits = np.log(p)
        scores, _ = Method.metric(model, logits, y, info)
        reference, _ = Method.metric(model, logits.astype(np.float32), y, info)
        np.testing.assert_allclose(scores, reference, atol=1e-7)
        np.testing.assert_allclose(check_softmax(p), p.astype(float) / p.astype(float).sum(1, keepdims=True))

    def test_brier_checks_indices_and_probabilities_before_scoring(self):
        from TALENT.model.lib.calibration import brier_score

        for label in (-1, 0.9, 3, np.nan, np.inf, 1j):
            with self.subTest(label=label), self.assertRaises(ValueError):
                brier_score([label], [[0., 0., 1.]])
        for bad in ([], [[np.nan, np.nan]], [[0., 0.]], [[-1., 2.]], [.2, .3]):
            with self.subTest(probabilities=bad), self.assertRaises(ValueError):
                brier_score([0], bad)
        for labels in ([0, 1], [False, True], [[0.], [1.]]):
            self.assertAlmostEqual(brier_score(labels, [.2, .8]), .04)
        self.assertAlmostEqual(brier_score([2.], [[.1, .2, .7]]), .14)

    def test_ece_checks_class_indices_before_casting(self):
        from TALENT.model.lib.calibration import expected_calibration_error as ece

        for label in (0.9, -1, 2, np.nan, np.inf, 1j):
            with self.subTest(label=label), self.assertRaises(ValueError):
                ece([label], [[1., 0.]])
        for labels in ([0, 1], [False, True], [[0.], [1.]]):
            self.assertAlmostEqual(ece(labels, [.2, .8]), .2)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "example plots require matplotlib")
    def test_elo_script_uses_loss_direction_for_merged_results(self):
        from visualization import elo

        scores = pd.DataFrame({"a": [1], "b": [0.5]}, index=["dataset"])
        with patch("pandas.read_excel", return_value=scores), patch.object(elo, "plot_elo_scores") as plot:
            elo.plot_benchmark_ratings()
        ratings = {call.kwargs["path"]: call.args[0] for call in plot.call_args_list}
        self.assertEqual(ratings["elo_all.pdf"], {"a": 1484., "b": 1516.})
        self.assertEqual(ratings["elo_reg.pdf"], ratings["elo_all.pdf"])
        self.assertEqual(ratings["elo_bin.pdf"], {"a": 1516., "b": 1484.})
        self.assertEqual(ratings["elo_multi.pdf"], ratings["elo_bin.pdf"])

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

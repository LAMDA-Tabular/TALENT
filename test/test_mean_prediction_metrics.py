import unittest

import numpy as np

from TALENT.benchmark import mean_prediction_metrics
from TALENT.model.lib.evaluation import evaluate
from TALENT.model.method_registry import OutputType


class MeanPredictionTests(unittest.TestCase):
    def evaluate_predictions(self, task, train, test, predictions, output_type=None):
        class Predictor:
            def predict(self, data, info, model_name):
                return (0.25,), ("ExistingMetric",), np.asarray(predictions)

        result = evaluate(
            Predictor(), (None, None, {"train": np.array(train)}),
            (None, None, {"test": np.array(test)}), {"task_type": task},
            "best", output_type=output_type,
        )
        self.assertIsNone(result["threshold"])
        self.assertEqual(result["validation_predict_time"], 0)
        self.assertEqual(result["metric_names"][0], "ExistingMetric")
        return dict(zip(result["metric_names"], result["metrics"]))

    def test_binary_uses_probability_and_training_label_order(self):
        scores = self.evaluate_predictions(
            "binclass", ["yes", "no"], ["yes", "yes"],
            [[0.4, 0.6], [0.2, 0.8]], OutputType.PROBABILITIES,
        )
        self.assertEqual(scores["ObservedMean"], 1.0)
        self.assertAlmostEqual(scores["PredictedMean"], 0.7)
        self.assertAlmostEqual(scores["CalibrationBias"], 0.3)

    def test_binary_logits(self):
        scores = self.evaluate_predictions(
            "binclass", [0, 1], [0, 1], [0.0, 0.0], OutputType.LOGITS,
        )
        self.assertEqual(scores["CalibrationBias"], 0.0)

    def test_regression_uses_original_units(self):
        scores = self.evaluate_predictions("regression", [1, 2], [2, 6], [[5], [7]])
        self.assertEqual(scores["ObservedMean"], 4.0)
        self.assertEqual(scores["PredictedMean"], 6.0)
        self.assertEqual(scores["CalibrationBias"], -2.0)

    def test_no_scalar_bias_for_multiclass_or_hard_labels(self):
        for task, output, kind in [
            ("multiclass", [[0.1, 0.3, 0.6]], OutputType.PROBABILITIES),
            ("binclass", [1], OutputType.CLASS_LABELS),
        ]:
            with self.subTest(task=task):
                scores = self.evaluate_predictions(task, [0, 1, 2], [1], output, kind)
                self.assertEqual(scores, {"ExistingMetric": 0.25})

    def test_reject_ambiguous_pairs(self):
        for y, pred in [([], []), ([1], [0, 1]), ([1, 0], [[0.3, 0.7]])]:
            with self.assertRaises(ValueError):
                mean_prediction_metrics(y, pred)

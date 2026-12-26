import importlib.util
import tempfile
import unittest

import numpy as np

import TALENT


BASELINES = ("DecisionTree", "ExtraTrees", "AdaBoost", "HistGradientBoosting", "ElasticNet", "LDA", "figs", "scorecard", "ngboost")
OPTIONAL = {"figs": "imodels", "scorecard": "optbinning", "ngboost": "ngboost"}


def make_data(task):
    rng = np.random.default_rng(0)
    N, C, y = {}, {}, {}
    for part, rows in (("train", 150), ("val", 40), ("test", 30)):
        N[part] = rng.normal(size=(rows, 3))
        C[part] = rng.choice(["a", "b"], size=(rows, 1)).astype(object)
        score = N[part][:, 0] + (C[part][:, 0] == "a")
        y[part] = {
            "regression": 1000 * score + 5000,
            "binclass": (score > 0.5).astype(int),
            "multiclass": np.digitize(score, [0, 1]),
        }[task]
    train_val = tuple({k: D[k] for k in ("train", "val")} for D in (N, C, y))
    test = tuple({"test": D["test"]} for D in (N, C, y))
    return train_val, test, {"task_type": task, "n_num_features": 3, "n_cat_features": 1}


class ClassicalBaselineTests(unittest.TestCase):
    def test_predictions(self):
        for name in BASELINES:
            if name in OPTIONAL and importlib.util.find_spec(OPTIONAL[name]) is None:
                continue
            spec = TALENT.get_method_spec(name)
            tasks = ["regression"] if spec.supports_regression else []
            tasks += ["binclass"] if spec.supports_classification else []
            tasks += ["multiclass"] if spec.supports_classification and name != "scorecard" else []
            for task in tasks:
                with self.subTest(name=name, task=task), tempfile.TemporaryDirectory() as path:
                    train_val, test, info = make_data(task)
                    options = {"config": {"model": {"n_estimators": 32}, "fit": {}}} if name == "ExtraTrees" else {}
                    result = TALENT.run(name, train_val, test, info, device="cpu", save_path=path, **options)
                    predictions = np.asarray(result.predictions)
                    y = test[2]["test"]
                    self.assertTrue(np.isfinite(predictions).all())
                    if task == "regression":
                        self.assertEqual(predictions.shape, y.shape)
                        self.assertLess(np.mean((predictions - y) ** 2), 0.5 * np.var(y))
                    else:
                        self.assertEqual(predictions.shape, (len(y), len(np.unique(y))))
                        np.testing.assert_allclose(predictions.sum(axis=1), 1)
                        accuracy = np.mean(predictions.argmax(axis=1) == y)
                        self.assertGreater(accuracy, np.bincount(y).max() / len(y))


if __name__ == "__main__":
    unittest.main()

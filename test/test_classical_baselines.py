import importlib.util
import tempfile
import unittest
from pathlib import Path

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
    def test_logreg_saved_penalties(self):
        train, test, info = make_data("binclass")
        # Avoid perfect separation when fitting without regularization.
        train[2]["train"][::7] ^= 1
        with tempfile.TemporaryDirectory() as path:
            def predict(model):
                result = TALENT.run("LogReg", train, test, info, device="cpu",
                                    save_path=path, config={"model": model})
                self.assertTrue(np.isfinite(result.predict_proba).all())
                return result.predict_proba

            default = TALENT.run("LogReg", train, test, info, device="cpu", save_path=path)
            self.assertNotIn("penalty", default.config["model"])
            legacy = dict(default.config["model"], penalty="l2")
            np.testing.assert_allclose(predict(legacy), default.predict_proba)
            for penalty in ("l1", "elasticnet", None):
                with self.subTest(penalty=penalty):
                    model = dict(penalty=penalty, solver="saga", max_iter=2000)
                    if penalty == "elasticnet":
                        model["l1_ratio"] = 0.3
                    before = model.copy()
                    predict(model)
                    self.assertEqual(model, before)

    def test_tabr_ohe_preserves_the_only_predictive_feature(self):
        for categorical_only in (False, True):
            with self.subTest(categorical_only=categorical_only), tempfile.TemporaryDirectory() as path:
                train, test, info = make_data("binclass")
                for N, C, y in (train, test):
                    for part in y:
                        N[part].fill(0)
                        y[part] = (C[part][:, 0] == "a").astype(int)
                if categorical_only:
                    train, test = (None, *train[1:]), (None, *test[1:])
                    info["n_num_features"] = 0
                result = TALENT.run("DecisionTree", train, test, info, device="cpu",
                                    cat_policy="tabr_ohe", save_path=path)
                np.testing.assert_array_equal(result.predict_labels, test[2]["test"])

    def test_predict_keeps_fitted_estimator_and_explicit_restore_reads_latest(self):
        train, test, info = make_data("binclass")
        with tempfile.TemporaryDirectory() as path:
            options = dict(device="cpu", save_path=path, return_method=True, seed=0)
            first = TALENT.run("DecisionTree", train, test, info, **options)
            flipped = (*train[:2], {k: 1 - y for k, y in train[2].items()})
            latest = TALENT.run("DecisionTree", flipped, test, info, **options)
            TALENT.run("knn", train, test, info, **options)
            self.assertEqual(len(list(Path(path).rglob("best-val-0.pkl"))), 2)
            self.assertFalse(np.array_equal(first.predictions, latest.predictions))
            replay = first.method.predict(test, info, "best-val")[-1]
            np.testing.assert_array_equal(replay, first.predictions)
            restored = type(first.method)(first.method.args, is_regression=False)
            restored.fit(flipped, info, train=False)
            np.testing.assert_array_equal(restored.predict(test, info, "best-val")[-1], latest.predictions)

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

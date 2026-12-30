"""TabSwift preprocessing contracts without network access or model weights."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import PowerTransformer

import TALENT


@unittest.skipUnless(importlib.util.find_spec("psutil"), "TabSwift requires psutil")
class TabSwiftTests(unittest.TestCase):
    def test_default_and_local_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "swift.ckpt"
            path.touch()
            for mode in (None, "balanced", "pca", "unknown"):
                general = {"model_path": str(path)}
                if mode:
                    general["feature_reduction"] = mode
                args = TALENT.build_args("tabswift", device="cpu", save_path=tmp,
                                         config={"general": general})
                for reg in (False, True):
                    method = TALENT.get_method_spec("tabswift").get_class()(args, reg)
                    if mode == "unknown":
                        with self.assertRaisesRegex(ValueError, "feature_reduction"):
                            method.construct_model()
                    else:
                        method.construct_model()
                        self.assertEqual(method.model.feature_reduction, mode or "balanced")

    def test_balanced_views_and_query_alignment(self):
        from TALENT.model.lib.tabswift.preprocessing import EnsembleGenerator, EnsembleGenerator_Reg

        rng = np.random.default_rng(17)
        for width, members in [(1, 1), (99, 4), (100, 4), (101, 1), (301, 5), (1700, 16)]:
            X = rng.normal(size=(24, width + 2))
            X[:, :2] = 1
            for generator in (EnsembleGenerator, EnsembleGenerator_Reg):
                reg = generator is EnsembleGenerator_Reg
                y = rng.normal(size=len(X)) if reg else np.arange(len(X)) % 3
                with self.subTest(width=width, members=members, reg=reg):
                    def fit(seed):
                        return generator(members, max_features=100, random_state=seed,
                                         class_shift=not reg, norm_methods=["none"]).fit(X, y)

                    fitted = fit(41)
                    ids = np.array(fitted.feature_shuffle_patterns_["none"])
                    np.testing.assert_array_equal(ids, fit(41).feature_shuffle_patterns_["none"])
                    self.assertEqual(ids.shape, (members, min(width, 100)))
                    self.assertTrue(all(len(set(row)) == ids.shape[1] for row in ids))
                    counts = np.bincount(ids.ravel(), minlength=width)
                    self.assertLessEqual(np.ptp(counts), 1)
                    self.assertEqual(np.count_nonzero(counts), min(width, 100 * members))
                    if width > 100:
                        self.assertFalse(np.array_equal(ids, fit(42).feature_shuffle_patterns_["none"]))
                    views, labels = fitted.transform(X[:3])["none"]
                    np.testing.assert_allclose(views[:, :3], views[:, -3:])
                    repeated, _ = fitted.transform(X[1:2])["none"]
                    np.testing.assert_allclose(repeated[:, -1], views[:, -2])
                    if reg:
                        np.testing.assert_array_equal(labels, np.broadcast_to(y, labels.shape))

    def test_all_constant_training_features(self):
        from TALENT.model.lib.tabswift.preprocessing import EnsembleGenerator, EnsembleGenerator_Reg

        for generator in (EnsembleGenerator, EnsembleGenerator_Reg):
            for members in (1, 16):
                with self.assertRaisesRegex(ValueError, "non-constant training feature"):
                    generator(members, max_features=100).fit(np.ones((8, 110)), np.arange(8))

    def test_pca_projects_context_and_queries_identically(self):
        from TALENT.model.lib.tabswift.classifier import TabSwiftClassifier
        from TALENT.model.lib.tabswift.regressor import TabSwiftRegressor

        rng = np.random.default_rng(42)
        with torch.random.fork_rng(devices=[]):
            for cls in (TabSwiftClassifier, TabSwiftRegressor):
                model = cls(feature_reduction="pca", random_state=3)
                model.device_ = torch.device("cpu")
                for shape in [(80, 100), (32, 120), (240, 150)]:
                    X = rng.normal(size=shape)
                    fitted = model._apply_dimensionality_transform(X, is_fitting=True)
                    replayed = model._apply_dimensionality_transform(X)
                    self.assertEqual(fitted.shape[1], min(*shape, 100) if shape[1] > 100 else shape[1])
                    np.testing.assert_allclose(fitted, replayed, atol=1e-6)
                    if shape[1] <= 100:
                        np.testing.assert_array_equal(fitted, X)

    def test_power_transform_matches_sklearn(self):
        from TALENT.model.lib.tabswift.preprocessing import _TabSwiftPowerTransformer

        rng = np.random.default_rng(9)
        X = rng.normal(size=(240, 6))
        X[:, 1] = np.exp(X[:, 1]) - 1
        X[:, 2] = X[:, 2].round()
        X[:, 3] = np.abs(X[:, 3])
        X[:, 4] = 0
        X[:, 5] = -np.abs(X[:, 5])
        for dtype in (np.float32, np.float64):
            data = X.astype(dtype)
            reference = PowerTransformer()
            fast = _TabSwiftPowerTransformer()
            np.testing.assert_allclose(fast.fit_transform(data), reference.fit_transform(data),
                                       atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(fast.transform(data[:10]), reference.transform(data[:10]),
                                       atol=1e-5, rtol=1e-5)

import unittest

import numpy as np
import torch

from TALENT.model.lib.data import num_enc_process
from TALENT.model.lib.num_embeddings import UnaryEncoding


class UnaryEncodingTest(unittest.TestCase):
    def test_tree_single_bin_preserves_float64_minimum(self):
        # 0.7 rounds down in float32. A rounded left edge makes both bits 1.
        y = np.repeat([0, 1], [90, 30])
        x = np.where(y[:, None] == 0, 0.7, 1.7)
        probe = np.array([[0.6], [0.7], [np.nextafter(0.7, 1.0)], [1.7]])
        for regression in (False, True):
            with self.subTest(regression=regression):
                train, encoder = num_enc_process(
                    {"train": x.copy()}, "T_Unary", n_bins=2,
                    y_train=y.astype(float) if regression else y,
                    is_regression=regression,
                )
                test, _ = num_enc_process(
                    {"test": probe.copy()}, "T_Unary", encoder=encoder
                )
                np.testing.assert_array_equal(train["train"], y[:, None])
                np.testing.assert_array_equal(test["test"], [[0], [0], [1], [1]])

    def test_tree_edges_preserve_distinct_float64_endpoints(self):
        # These endpoints would collapse to the same value in float32.
        x = np.array([[1.0], [1.0], [1.0 + 1e-9]])
        train, _ = num_enc_process(
            {"train": x}, "T_Unary", n_bins=2, y_train=np.array([0, 0, 1]),
        )
        np.testing.assert_array_equal(train["train"], [[0], [0], [1]])

    def test_mixed_bins_preserve_leading_dimensions(self):
        encoder = UnaryEncoding([
            torch.tensor([0.0, 1.0, 2.0, 3.0]),
            torch.tensor([-2.0, 5.0]),
        ])
        rows = torch.tensor([[2.5, 1.0], [0.5, 7.0], [0.0, -2.0], [1.0, -3.0]])
        for shape in ((2, 4, 2), (2, 2, 2, 2)):
            with self.subTest(shape=shape):
                x = rows.repeat(2, 1).reshape(shape)
                expected = encoder(x.reshape(-1, 2)).reshape(*shape[:-1], 4)
                torch.testing.assert_close(encoder(x), expected)

    def test_one_more_bit_is_set_for_each_bin(self):
        encoder = UnaryEncoding([torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0])])
        x = torch.tensor([[0.0], [0.5], [1.5], [2.5], [3.5], [4.0]])
        expected = torch.tensor([
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
        ])
        torch.testing.assert_close(encoder(x), expected)

    def test_features_with_different_bin_counts(self):
        encoder = UnaryEncoding([
            torch.tensor([0.0, 1.0, 2.0, 3.0]),
            torch.tensor([-2.0, 5.0]),
        ])
        x = torch.tensor([[2.5, 1.0], [0.5, 7.0], [0.0, -2.0], [1.0, -3.0]])
        expected = torch.tensor([
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
        ])
        torch.testing.assert_close(encoder(x), expected)

    def test_single_bin_preserves_binary_feature_across_splits(self):
        # The median equals the minimum and 120 rows cannot form two
        # leaves with min_samples_leaf=64. Both policies yield one bin.
        y = np.repeat([0, 1], [90, 30])
        x = y[:, None].astype(float)
        probe = np.array([[0.0], [1.0]])
        for policy in ("Q_Unary", "T_Unary"):
            with self.subTest(policy=policy):
                train, encoder = num_enc_process(
                    {"train": x.copy(), "val": probe.copy()},
                    policy, n_bins=2, y_train=y,
                )
                test, _ = num_enc_process(
                    {"test": probe.copy()}, policy, encoder=encoder
                )
                np.testing.assert_array_equal(train["train"], x)
                np.testing.assert_array_equal(train["val"], probe)
                np.testing.assert_array_equal(test["test"], probe)


if __name__ == "__main__":
    unittest.main()

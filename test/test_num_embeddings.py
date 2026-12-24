import unittest

import numpy as np
import torch

from TALENT.model.lib.data import num_enc_process
from TALENT.model.lib.num_embeddings import UnaryEncoding


class UnaryEncodingTest(unittest.TestCase):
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

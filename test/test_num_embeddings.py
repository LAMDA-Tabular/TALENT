import unittest

import torch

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
        encoder = UnaryEncoding([torch.tensor([0.0, 1.0, 2.0, 3.0]), torch.tensor([0.0, 5.0])])
        x = torch.tensor([[2.5, 1.0], [0.5, 7.0]])
        expected = torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0]])
        torch.testing.assert_close(encoder(x), expected)


if __name__ == "__main__":
    unittest.main()

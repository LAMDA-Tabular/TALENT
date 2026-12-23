"""Small CPU regressions for missing feature groups and partial mini-batches."""

import tempfile
import unittest

import numpy as np
import torch

from TALENT.api import run
from TALENT.model.methods.base import _BatchNormSampler
from TALENT.model.models.trompt import Trompt


class MethodBatchTest(unittest.TestCase):
    def test_batchnorm_preserves_every_row_in_order(self):
        for size, lengths in [(8, [4, 4]), (9, [4, 5]), (10, [4, 4, 2]), (3, [3])]:
            with self.subTest(size=size):
                sampler = _BatchNormSampler(range(size), batch_size=4, drop_last=False)
                batches = list(sampler)
                self.assertEqual(len(sampler), len(lengths))
                self.assertEqual([len(batch) for batch in batches], lengths)
                self.assertEqual([i for batch in batches for i in batch], list(range(size)))

    def test_final_single_row_in_training_validation_and_test(self):
        rng = np.random.default_rng(42)
        sizes = {"train": 17, "val": 9, "test": 9}
        x = {key: rng.normal(size=(size, 3)) for key, size in sizes.items()}
        y = {key: rng.normal(size=size) for key, size in sizes.items()}
        train = ({k: x[k] for k in ("train", "val")}, None, {k: y[k] for k in ("train", "val")})
        test = ({"test": x["test"]}, None, {"test": y["test"]})
        info = dict(task_type="regression", n_num_features=3, n_cat_features=0)
        for name in ("resnet", "modernNCA"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as path:
                result = run(name, train, test, info, max_epoch=1, batch_size=8,
                             device="cpu", save_path=path)
                self.assertEqual(len(result.predictions), sizes["test"])
                self.assertTrue(np.isfinite(np.asarray(result.predictions)).all())

    def test_trompt_categorical_only(self):
        model = Trompt(n_num_features=0, cat_cardinalities=[2, 3], d_out=2, P=4, d=8, n_cycles=2)
        categories = torch.tensor([[0, 0], [1, 2], [1, 1]])
        self.assertEqual(model.forward_for_training(None, categories).shape, (3, 2, 2))
        self.assertEqual(model(None, categories).shape, (3, 2))

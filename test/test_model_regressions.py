"""Small CPU regressions for the packaged estimators. No checkpoints required."""

import importlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch


class DistributionTests(unittest.TestCase):
    def test_tabpfn_cdf_and_mass_on_shifted_unequal_intervals(self):
        from TALENT.model.lib.tabpfn_v2.tabpfn.utils import _cdf, translate_probs_across_borders

        logits = torch.zeros(1, 2)
        edges = torch.tensor([1., 3., 7.])
        points = torch.tensor([0., 2., 3., 5., 8.])
        cdf = _cdf(logits, edges, points)
        torch.testing.assert_close(cdf, torch.tensor([[0., .25, .5, .75, 1.]]))
        mass = translate_probs_across_borders(logits, frm=edges, to=points)
        torch.testing.assert_close(mass, torch.full((1, 4), .25))

    def test_tabpfn_decreasing_transform_returns_ascending_contiguous_borders(self):
        from TALENT.model.lib.tabpfn_v2.tabpfn.utils import _transform_borders_one

        reverse = SimpleNamespace(inverse_transform=lambda x: -x)
        _, descending, edges = _transform_borders_one(
            np.array([1., 3., 7.]), reverse, repair_nan_borders_after_transform=True
        )
        self.assertTrue(descending)
        torch.testing.assert_close(torch.as_tensor(edges), torch.tensor([-7., -3., -1.], dtype=torch.double))

    def test_power_transform_reverts_zero_or_multiple_columns(self):
        from TALENT.model.lib.tabpfn_v2.tabpfn.model.preprocessing import SafePowerTransformer

        transformer = SafePowerTransformer()
        for indices in ([], [0], [0, 2]):
            transformer.revert_indices_ = np.array(indices, dtype=int)
            raw = np.ones((3, 4))
            expected = np.zeros_like(raw)
            expected[:, indices] = 1
            actual = transformer._revert_failed_features(np.zeros_like(raw), raw)
            np.testing.assert_array_equal(actual, expected)

    def test_hyperfast_leave_one_out_across_batch_boundary(self):
        from TALENT.model.lib.hyperfast.utils import NN

        values = torch.arange(151.).square().view(-1, 1)
        labels = torch.arange(len(values))
        model = NN(values, labels)
        small = model.predict_from_training_with_LOO()
        self.assertFalse((small == labels).any())
        torch.testing.assert_close(small, model.predict_from_training_with_LOO(mini_batches=False))

    def test_hyperfast_rare_class_survives_subsampling(self):
        from TALENT.model.models.hyperfast import HyperFastClassifier

        model = SimpleNamespace(n_classes_=3, batch_size=3, _cfg=SimpleNamespace(n_dims=1))
        x = torch.arange(12.).view(6, 2)
        y = torch.tensor([0, 0, 0, 0, 1, 2])
        with patch("torch.randperm", side_effect=lambda n, **kwargs: torch.arange(n, **kwargs)):
            rows, sampled = HyperFastClassifier._sample_data(model, x, y)
        self.assertEqual(len(rows), 3)
        self.assertEqual(sampled.unique().tolist(), [0, 1, 2])

    def test_tabptm_assigns_unused_neighbours_per_row(self):
        from TALENT.model.methods.tabptm import TabPTMMethod

        method = SimpleNamespace(
            distance="man", numK=4, mi=torch.ones(1),
            centers=[torch.tensor([[0.], [1.]]), torch.tensor([[5.], [6.]]), torch.tensor([[9.]])],
        )
        rows = torch.tensor([[0.], [6.]])
        features = TabPTMMethod.get_meta_feature_allclass(method, rows)
        expected = torch.tensor([[0., 1., 5., 9.], [0., 1., 3., 5.]], dtype=torch.double)
        torch.testing.assert_close(features[:, 0, 0, :4], expected)
        self.assertEqual(features[:, :, 0, 5].argmax(dim=1).tolist(), [0, 1])
        method.numK = 2
        features = TabPTMMethod.get_meta_feature_allclass(method, rows, torch.tensor([0, 0]), True)
        torch.testing.assert_close(features[:, 0, 0, 0], torch.tensor([1., 0.], dtype=torch.double))


class ModelTests(unittest.TestCase):
    def test_grande_split_gradients_in_both_precisions(self):
        from TALENT.model.models.grande import GRANDE

        for dtype in (torch.float32, torch.float64):
            model = GRANDE(batch_size=2, task_type="regression", n_estimators=1, depth=1,
                           number_of_variables=2)
            model.build_model()
            model.to(dtype)
            with torch.no_grad():
                model.split_index_array.zero_()
                model.split_values.zero_()
                model.leaf_classes_array.copy_(torch.tensor([[1., -1.]]))
                model.features_by_estimator.copy_(torch.tensor([[0, 1]]))
            rows = torch.tensor([[1., 2.], [-1., 2.]], dtype=dtype)
            prediction = model(rows)
            self.assertEqual(prediction.dtype, dtype)
            self.assertEqual(sorted(prediction.flatten().tolist()), [-1., 1.])
            prediction.sum().backward()
            for parameter in (model.split_values, model.split_index_array):
                self.assertGreater(parameter.grad.abs().sum().item(), 0.)

    def test_amformer_keeps_independent_category_codes(self):
        from TALENT.model.models.amformer import AMFormer

        model = AMFormer(0, 2, [2, 3], 1, 8, 1, 0., 0., [2], [2], [2], True, "mix", False, heads=2)
        seen = []
        model.categorical_embeds.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
        model.eval()(None, torch.tensor([[0, 0], [1, 2]]))
        self.assertEqual(seen[0].tolist(), [[2, 4], [3, 6]])

    def test_bishop_bins_and_evaluation(self):
        from TALENT.model.lib.bishop.embed import CatEmb, NumEmb

        num = NumEmb(1, 2).double()
        data = torch.tensor([[1.], [2.], [3.]], dtype=torch.double)
        num.get_bins(data)
        torch.testing.assert_close(num.quantiles, data.T)
        self.assertFalse(torch.equal(num(data)[0], num(data)[1]))
        category = CatEmb(2, 4, 3, share=False, full_dropout=True, emb_dropout=.5).eval()
        x = torch.tensor([[0, 2]])
        self.assertEqual(category(x).shape, (1, 2, 4))
        torch.testing.assert_close(category(x)[0, 0], category.embeddings[0].weight[0])

    def test_sparsemax_does_not_mutate_logits_or_drop_singleton_axes(self):
        for name in ("danets.sparsemax", "node.nn_utils", "tabnet.sparsemax", "tabcaps.model.sparsemax"):
            with self.subTest(module=name):
                mod = importlib.import_module("TALENT.model.lib." + name)
                x = torch.tensor([[[.1, .2, .3]], [[1., 2., 3.]]], requires_grad=True)
                old = x.detach().clone()
                y = mod.SparsemaxFunction.apply(x, -1)
                torch.testing.assert_close(x, old)
                y.square().sum().backward()
                self.assertEqual(x.grad.shape, x.shape)
                torch.testing.assert_close(x.grad.sum(-1), torch.zeros(2, 1))

    def test_tokenizer_and_projection_options(self):
        from TALENT.model.models.excelformer import Tokenizer
        from TALENT.model.models.protogate import HybridSort
        from TALENT.model.models.snn import SNN
        from TALENT.model.models.tabptm import TabPTM

        x = torch.ones(3, 2)
        self.assertEqual(Tokenizer(2, None, 4, bias=False)(x).shape, (3, 2, 4))
        self.assertEqual(HybridSort()(x).dtype, x.dtype)
        net = SNN(d_in=2, d_layers=[8], dropout=0., d_out=1, categories=None, d_embedding=2)
        self.assertEqual(net.d_embedding, 8)
        head = TabPTM(distance="euc", is_regression=True, d_in=2, d_out=1, d_layers=[], dropout=0.)
        self.assertEqual(head(torch.ones(3, 1, 1, 4)).shape, (3,))

    def test_tab_caps_accepts_unlabelled_and_singleton_batches(self):
        from TALENT.model.lib.tabcaps.lib.utils import PredictDataset
        from TALENT.model.lib.tabcaps.model.AbstractLayer import AbstractLayer

        data = PredictDataset(torch.ones(1, 4))
        self.assertEqual(data[0].shape, (4,))
        layer = AbstractLayer(4, 2, 2).eval()
        self.assertEqual(layer(data[0].unsqueeze(0)).shape, (1, 2))

    def test_single_neuron_and_projected_backbone(self):
        from TALENT.model.models.tangos import Tangos
        from TALENT.model.lib.tabr.utils import make_module

        x = torch.randn(4, 3)
        net = Tangos(d_in=3, d_out=1, d_layers=[1], dropout=0., lambda1=1., lambda2=1.)
        self.assertEqual(net.cal_tangos_loss(x)[1].item(), 0.)
        backbone = make_module("ResNet", d_in=3, d_block=4, d_out=2, n_blocks=1,
                               d_hidden_multiplier=2, normalization="none", first_normalization=False,
                               dropout=0.)
        self.assertEqual(backbone(x).shape, (4, 2))

    def test_saint_attention_dropout_is_training_only(self):
        from TALENT.model.models.saint import Attention

        layer = Attention(dim=4, heads=1, dim_head=4, dropout=1.)
        x = torch.ones(3, 2, 4)
        torch.testing.assert_close(layer(x), layer.to_out.bias.expand_as(x))
        layer.eval()
        self.assertFalse(torch.equal(layer(x), layer.to_out.bias.expand_as(x)))

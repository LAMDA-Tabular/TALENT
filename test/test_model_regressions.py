"""Small CPU regressions for the packaged estimators. No checkpoints required."""

import importlib
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch


class DistributionTests(unittest.TestCase):
    def test_safe_power_preserves_degenerate_columns_and_fits_the_rest(self):
        from sklearn.base import clone
        from TALENT.model.lib.tabpfn_v2.tabpfn.model.preprocessing import SafePowerTransformer
        from TALENT.model.lib.tabpfn_v2.tabpfn.preprocessing import EnsembleConfig, PreprocessorConfig

        x = np.column_stack(([2., np.nan, 2., 2., 2.], [np.nan] * 5, [1., 3., 7., 9., 30.]))
        for name, method in (("safepower_box", "box-cox"), ("safepower", "yeo-johnson")):
            with self.subTest(method=method):
                tr = SafePowerTransformer(method=method, standardize=False, copy=False)
                z = tr.fit_transform(x.copy())
                np.testing.assert_array_equal(tr.revert_indices_, [0, 1])
                np.testing.assert_allclose(z[:, :2], x[:, :2])
                ref = clone(tr).fit_transform(x[:, 2:].copy())
                np.testing.assert_allclose(z[:, 2:], ref)
                new = np.array([[10., 20., 7.]])
                np.testing.assert_allclose(tr.inverse_transform(tr.transform(new.copy())), new)
                pipe = EnsembleConfig(PreprocessorConfig(name), False, "no", 0, None, None)
                out = pipe.to_pipeline(random_state=0).fit_transform(x.copy(), []).X
                self.assertEqual(out.shape, x.shape)
                self.assertTrue(np.isfinite(out).all())

    def test_tabpfn_regression_fits_target_transforms_per_subsample(self):
        from sklearn.preprocessing import StandardScaler
        from TALENT.model.lib.tabpfn_v2.tabpfn.preprocessing import (
            EnsembleConfig, PreprocessorConfig, fit_preprocessing,
        )

        rng = np.random.default_rng(42)
        x, y = rng.normal(size=(128, 4)), rng.lognormal(size=128)
        prototype = StandardScaler()
        configs = EnsembleConfig.generate_for_regression(
            n=4, subsample_size=64, max_index=len(y), add_fingerprint_feature=False,
            polynomial_features="no", feature_shift_decoder="shuffle",
            preprocessor_configs=[PreprocessorConfig("none")],
            target_transforms=[prototype], random_state=123,
        )
        # Check inverse transforms only after all members have been fitted.
        fitted = list(fit_preprocessing(
            configs, x, y, random_state=123, cat_ix=[], n_workers=1, parallel_mode="block",
        ))
        self.assertEqual(len(fitted), 4)
        for cfg, _, _, transformed, _ in fitted:
            restored = cfg.target_transform.inverse_transform(transformed[:, None]).ravel()
            np.testing.assert_allclose(restored, y[cfg.subsample_ix])
        self.assertFalse(hasattr(prototype, "mean_"))

    def test_tabptm_excludes_only_the_sampled_training_row(self):
        from TALENT.model.lib.tabptm.utils_tabptm import prepare_meta_feature_regression, TabPTMData
        from TALENT.model.methods.tabptm import TabPTMMethod

        x = torch.ones(8, 1, dtype=torch.double)
        y = torch.arange(8, dtype=torch.double)
        args = SimpleNamespace(centers_num=4, seed=8)
        centers, ids = prepare_meta_feature_regression(
            {"train": x.numpy()}, {"train": y.numpy()}, args, return_indices=True
        )
        method = object.__new__(TabPTMMethod)
        method.distance, method.numK = "maneucbra", 6
        method.mi, method.centers = x[0], torch.from_numpy(centers)
        method.center_indices = torch.from_numpy(ids)
        data = TabPTMData(SimpleNamespace(is_regression=True), {"train": x}, {"train": y},
                          {}, "train", return_index=True)
        loader = torch.utils.data.DataLoader(data, batch_size=3, sampler=list(reversed(range(8))))
        for rows, labels, indices in loader:
            features = method.get_meta_feature_regression(rows, is_training=True, row_indices=indices)
            self.assertTrue(features.isfinite().all())
            for label, row in zip(labels, features[:, 0, :, method.numK:]):
                for neighbours in row:
                    self.assertEqual(set(neighbours.tolist()), set(ids) - {label.item()})
        # Query rows at prediction time are allowed to match training features.
        self.assertEqual(set(method.get_meta_feature_regression(x)[0, 0, 0, 6:].tolist()), set(ids))

    def test_tabptm_classification_keeps_unsampled_duplicates(self):
        from TALENT.model.lib.tabptm.utils_tabptm import prepare_meta_feature, TabPTMData
        from TALENT.model.methods.tabptm import TabPTMMethod

        x = torch.tensor([[0.], [0.], [3.], [5.], [1.], [2.], [4.], [6.]], dtype=torch.double)
        y = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
        args = SimpleNamespace(centers_num=3, seed=0)
        centers, ids = prepare_meta_feature({"train": x.numpy()}, {"train": y.numpy()}, args,
                                            return_indices=True)
        self.assertEqual(sum(i in ids[0] for i in (0, 1)), 1)
        method = object.__new__(TabPTMMethod)
        method.distance, method.numK, method.mi = "maneucbra", 4, torch.ones(1)
        method.centers = [torch.from_numpy(c) for c in centers]
        method.center_indices = [torch.from_numpy(i) for i in ids]
        data = TabPTMData(SimpleNamespace(is_regression=False), {"train": x}, {"train": y},
                          {}, "train", return_index=True)
        loader = torch.utils.data.DataLoader(data, batch_size=2, sampler=[1, 0])
        rows, labels, indices = next(iter(loader))
        train = method.get_meta_feature_allclass(rows, labels, is_training=True, row_indices=indices)
        for row, index in zip(train, indices.tolist()):
            nearest = row[0, :, 0]
            self.assertTrue((nearest > 0).all() if index in ids[0] else (nearest == 0).all())
        self.assertTrue((method.get_meta_feature_allclass(rows)[:, 0, :, 0] == 0).all())
        with self.assertRaisesRegex(ValueError, "row index"):
            method.get_meta_feature_allclass(rows, labels, is_training=True)

    def test_tabptm_bray_curtis_handles_zero_and_opposite_rows(self):
        from TALENT.model.methods.tabptm import TabPTMMethod

        method = object.__new__(TabPTMMethod)
        x = torch.tensor([[0.], [1.]])
        centers = torch.tensor([[0.], [2.], [-.5], [-1.]])
        for weights in (None, torch.ones(1)):
            d = method.bray_curtis_dist(x, centers, weights)
            self.assertTrue(d.isfinite().all())
            torch.testing.assert_close(d[0], torch.tensor([0., 1., 1., 1.]))
            torch.testing.assert_close(d[1, :3], torch.tensor([1., 1/3, 3.]))
            self.assertGreater(d[1, 3], d[1, 2])

    def test_tabptm_ranks_opposite_centres_after_finite_distances_across_classes(self):
        from TALENT.model.methods.tabptm import TabPTMMethod

        method = object.__new__(TabPTMMethod)
        method.distance, method.numK = "bra", 32
        method.mi = torch.ones(1, dtype=torch.double)
        method.centers = [torch.full((n, 1), v, dtype=torch.double)
                          for n, v in [(11, -1.), (12, -.5), (10, 1.7)]]
        rows = torch.tensor([[1.], [.5]], dtype=torch.double)
        features = method.get_meta_feature_allclass(rows)
        self.assertTrue(features.isfinite().all())
        # The two free slots go to finite neighbours, subject to class capacity.
        counts = (features[:, :, 0, 32:] > 0).sum(-1)
        self.assertEqual(counts.tolist(), [[10, 12, 10], [11, 11, 10]])
        self.assertTrue((features[:, 0, 0, 31] > 3).all())

    def test_tabpfn_descending_tails_and_ties(self):
        from TALENT.model.lib.tabpfn_v2.tabpfn.utils import (
            _transform_borders_one, translate_probs_across_borders,
        )

        for raw, expected in [
            ([np.nan, 3., 2., 1.], [0., 0.6, 0.4, 0.]),
            ([4., 3., 2., np.nan], [0., 0., 2/3, 1/3]),
            ([4., 3., 3., 1.], [0., 0.25, 0.25, 0.5]),
        ]:
            with self.subTest(raw=raw):
                transform = SimpleNamespace(inverse_transform=lambda x: np.array(raw))
                mask, descending, edges = _transform_borders_one(
                    np.arange(4.), transform, repair_nan_borders_after_transform=True
                )
                self.assertTrue(descending)
                self.assertTrue(np.all(np.diff(edges) >= 0))
                logits = torch.tensor([[1., 2., 3.]], dtype=torch.double).log().flip(-1)
                if mask is not None:
                    logits[..., mask] = -torch.inf
                mass = translate_probs_across_borders(
                    logits, frm=torch.as_tensor(edges), to=torch.arange(5, dtype=torch.double)
                )
                torch.testing.assert_close(mass, torch.tensor([expected], dtype=torch.double))

    def test_tabpfn_rejects_unusable_borders(self):
        from TALENT.model.lib.tabpfn_v2.tabpfn.utils import _transform_borders_one

        for raw in ([np.nan, np.nan, 0.], [1., 3., 2.]):
            transform = SimpleNamespace(inverse_transform=lambda x: np.array(raw))
            with self.assertRaises(ValueError):
                _transform_borders_one(np.arange(3.), transform, repair_nan_borders_after_transform=True)

    def test_safe_power_pipeline_and_inverse(self):
        from sklearn.base import clone
        from TALENT.model.lib.tabpfn_v2.tabpfn.model.preprocessing import (
            ReshapeFeatureDistributionsStep, SafePowerTransformer,
        )

        x = np.array([[1., 1.], [2., 3.], [3., 7.], [4., 50.], [5., 1000.]])
        pipe = clone(ReshapeFeatureDistributionsStep.get_all_preprocessors(5)['safepower'])
        z = pipe.fit_transform(x)
        self.assertFalse(pipe[0].standardize)
        np.testing.assert_array_equal(pipe[0].revert_indices_, [])
        np.testing.assert_allclose(pipe.transform(x), z)
        np.testing.assert_allclose(pipe.inverse_transform(z), x)

        # Only the first column crosses the threshold. Fallback must be the
        # identity on future data too, including values outside inverse support.
        train = np.column_stack((x[:, 0], x[:, 0] / 10))
        for copy in (True, False):
            tr = SafePowerTransformer(standardize=False, large_value_threshold=1., copy=copy)
            z = tr.fit_transform(train.copy())
            np.testing.assert_array_equal(tr.revert_indices_, [0])
            np.testing.assert_array_equal(z[:, 0], train[:, 0])
            np.testing.assert_allclose(clone(tr).fit(train.copy()).transform(train.copy()), z)
            test = np.array([[1000., 0.2], [-1000., 0.4]])
            np.testing.assert_allclose(tr.inverse_transform(tr.transform(test.copy())), test)

    def test_tabpfn_half_precision_rebinning_preserves_mass(self):
        from TALENT.model.lib.tabpfn_v2.tabpfn.utils import translate_probs_across_borders

        edges = torch.linspace(-3., 3., 1001)
        shifted = (edges[1:] + edges[:-1]) / 2
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                logits = torch.zeros(2, 1000, dtype=dtype)
                logits[1] = torch.linspace(-9., 9., 1000)
                mass = translate_probs_across_borders(logits, frm=edges, to=edges.clone())
                torch.testing.assert_close(mass, logits.float().softmax(-1), atol=0, rtol=0)
                moved = translate_probs_across_borders(logits, frm=edges, to=shifted)
                reference = translate_probs_across_borders(logits.double(), frm=edges.double(), to=shifted.double())
                torch.testing.assert_close(moved.double(), reference, atol=5e-7, rtol=1e-5)
                torch.testing.assert_close(moved.sum(-1), torch.ones(2))
                self.assertTrue((moved[0] > 0).all())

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
        method.center_indices = [torch.tensor([0, 1]), torch.tensor([2, 3]), torch.tensor([4])]
        features = TabPTMMethod.get_meta_feature_allclass(method, rows, torch.tensor([0, 0]), True,
                                                         row_indices=torch.tensor([0, 5]))
        torch.testing.assert_close(features[:, 0, 0, 0], torch.tensor([1., 0.], dtype=torch.double))

    def test_tabptm_redistributes_missing_and_remainder_slots(self):
        from TALENT.model.methods.tabptm import TabPTMMethod

        method = SimpleNamespace(
            distance="man", numK=32, mi=torch.ones(1),
            centers=[torch.arange(a, b).float()[:, None] for a, b in [(1, 11), (11, 26), (31, 46)]],
        )
        rows = torch.tensor([[0.], [1.]])
        method.center_indices = [c[:, 0].long() for c in method.centers]
        features = TabPTMMethod.get_meta_feature_allclass(method, rows, torch.tensor([0, 0]), True,
                                                         row_indices=torch.tensor([0, 1]))
        self.assertEqual((features[:, :, 0, 32:] == 1).sum(-1).tolist(), [[10, 12, 10], [9, 13, 10]])
        self.assertEqual(features[0, 0, 0, :32].tolist(), list(range(1, 23)) + list(range(31, 41)))
        self.assertEqual(features[1, 0, 0, :32].tolist(), list(range(1, 23)) + list(range(30, 40)))


class ModelTests(unittest.TestCase):
    def test_tabpfn_v2_balances_after_restoring_class_order(self):
        from unittest.mock import Mock
        from TALENT.model.lib.tabpfn_v2.tabpfn import classifier
        from TALENT.model.models import tabpfn_v2

        # The first prediction matches the training prior, the second is uniform.
        logits = torch.tensor([[2., 6., 1.], [1., 1., 1.]]).log()
        for module in (classifier, tabpfn_v2):
            cfg = Mock(spec=module.ClassifierEnsembleConfig, class_permutation=np.array([1, 0, 2]))
            model = module.TabPFNClassifier(device="cpu", softmax_temperature=1.0)
            model.n_features_in_ = 1
            model.n_classes_ = 3
            model.class_counts_ = np.array([6, 2, 1])
            model.preprocessor_ = SimpleNamespace(transform=lambda x: x)
            model.device_ = torch.device("cpu")
            model.use_autocast_ = False
            model.executor_ = SimpleNamespace(iter_outputs=lambda *a, **kw: iter([(logits, cfg)]))
            model.interface_config_ = SimpleNamespace(USE_SKLEARN_16_DECIMAL_PRECISION=False)
            x = np.ones((2, 1))
            np.testing.assert_allclose(model.predict_proba(x), [[6/9, 2/9, 1/9], [1/3]*3], atol=1e-7)
            model.balance_probabilities = True
            for average in (True, False):
                model.average_before_softmax = average
                with self.subTest(module=module.__name__, average=average):
                    np.testing.assert_allclose(model.predict_proba(x), [[1/3]*3, [.1, .3, .6]], atol=1e-7)

    def test_excelformer_float_regression_mixing(self):
        import TALENT
        from TALENT.model.methods.excelformer import ExcelFormerMethod

        rng = np.random.default_rng(0)
        x = {k: rng.normal(size=(n, 3)) for k, n in (("train", 32), ("val", 10))}
        y = {k: a[:, 0] + a[:, 1] for k, a in x.items()}
        info = dict(task_type="regression", n_num_features=3, n_cat_features=0)
        with tempfile.TemporaryDirectory() as path:
            args = TALENT.build_args("excelformer", device="cpu", seed=0, max_epoch=1,
                                     batch_size=16, save_path=path, tune=False)
            args.use_float = True
            args.config["model"].update(n_layers=1, n_heads=2, d_token=8)
            for mode in ("feat_mix", "hidden_mix"):
                with self.subTest(mode=mode):
                    args.config["training"]["mix_type"] = mode
                    method = ExcelFormerMethod(args, True)
                    method.fit((x, None, y), info)
                    self.assertEqual(method.mi_scores.dtype, torch.float32)
                    self.assertTrue(np.isfinite(method.trlog["train_loss"][-1]))

    def test_ptarl_zero_hidden_and_topic_vectors_have_finite_gradients(self):
        from TALENT.model.lib.ptarl.utils import run_one_epoch

        class ZeroVectors(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.topic = torch.nn.Parameter(torch.zeros(2, 3))
                self.hidden = torch.nn.Parameter(torch.zeros(4, 3))

            def forward(self, x, categories):
                return self.hidden[:, :1], x, self.hidden, None

        x, y = torch.full((4, 2), 0.5), torch.arange(4.0)
        data = torch.utils.data.TensorDataset(x, y)
        data.X_num, data.X_cat = x, None
        model = ZeroVectors()
        loss = run_one_epoch(
            model, torch.utils.data.DataLoader(data, batch_size=4),
            torch.nn.functional.mse_loss, "ptarl_ot", {}, regularize=True,
            ot_weight=0.25, diversity_weight=0.25, r_weight=0.25, diversity=False,
            optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
        )
        self.assertTrue(np.isfinite(loss))
        for param in model.parameters():
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertTrue(torch.isfinite(param).all())

    def test_grande_roundtrip_restores_estimator_features(self):
        from TALENT.model.models.grande import GRANDE

        def build():
            model = GRANDE(batch_size=2, task_type="regression", n_estimators=1,
                           depth=2, number_of_variables=4)
            model.build_model()
            return model.eval()

        model, restored = build(), build()
        restored.features_by_estimator.copy_(model.features_by_estimator.flip(1))
        state = model.state_dict()
        restored.load_state_dict(state, strict=True)
        x = torch.randn(8, 4)
        torch.testing.assert_close(restored.features_by_estimator, model.features_by_estimator)
        torch.testing.assert_close(restored(x), model(x))
        del state["features_by_estimator"]
        with self.assertRaises(RuntimeError):
            restored.load_state_dict(state, strict=True)
        state._metadata[""]["version"] = 1
        with self.assertWarnsRegex(UserWarning, "Legacy GRANDE"):
            restored.load_state_dict(state, strict=True)

    def test_amformer_predictions_are_independent_of_other_rows(self):
        from TALENT.model.models.amformer import AMFormer

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(8)
            model = AMFormer(4, 0, None, 2, 8, 1, 0., 0., [4], [2], [2],
                             True, "mix", False, heads=2).eval()
            x = torch.randn(3, 4)
            x[-1] *= 100
            alone = model(x[:1], None)
            torch.testing.assert_close(alone, model(x, None)[:1], rtol=1e-5, atol=1e-6)
            model.train()
            model(x, None).sum().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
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

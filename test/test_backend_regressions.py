"""Numerical and device checks for vendored model backends."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch


class BackendTests(unittest.TestCase):
    def test_tabpfn_layer_import_and_forward(self):
        from TALENT.model.lib.tabpfn.layer import TransformerEncoderLayer

        layer = TransformerEncoderLayer(d_model=8, nhead=2).eval()
        x = torch.randn(5, 2, 8)
        self.assertEqual(layer(x).shape, x.shape)

    def test_tabpfn_pdf_and_second_moment(self):
        from TALENT.model.lib.tabpfn_v2.tabpfn.model.bar_distribution import FullSupportBarDistribution

        model = FullSupportBarDistribution(torch.tensor([-2., 0., 2., 4.]))
        logits = torch.tensor([[0., 0., 0.]])
        torch.testing.assert_close(model.pdf(logits, torch.tensor([1.])), torch.tensor([1 / 6]))
        right = torch.tensor([[-torch.inf, -torch.inf, 0.]])
        normal = model.halfnormal_with_p_weight_before(torch.tensor(2.))
        expected = normal.variance + (normal.mean + 2).square()
        torch.testing.assert_close(model.mean_of_square(right).reshape(()), expected.reshape(()))

    def test_tabpfn_tail_quantiles_match_integrated_density(self):
        from TALENT.model.lib.tabpfn_v2.tabpfn.model.bar_distribution import FullSupportBarDistribution

        law = FullSupportBarDistribution(torch.tensor([-2., 0., 2., 4.]))
        logits = torch.tensor([[.1, .1, .8], [.8, .1, .1]]).log()
        torch.testing.assert_close(law.cdf(logits, torch.tensor([-2., 4.])),
                                   torch.tensor([[.05, .6], [.4, .95]]))
        grid = torch.linspace(4., 28., 2049)
        area = torch.trapezoid(law.pdf(logits[:1].expand(len(grid), -1), grid), grid)
        torch.testing.assert_close(area, 1 - law.cdf(logits[0], grid[:1])[0])
        torch.testing.assert_close(law.icdf(logits, .9)[0], torch.tensor(6.548981))
        for q in (.001, .05, .15, .5, .85, .95, .999):
            ys = law.icdf(logits, q)
            torch.testing.assert_close(law.cdf(logits, ys[:, None]), torch.full((2, 1), q))
        masked = torch.eye(3).log()
        torch.testing.assert_close(law.icdf(masked, 0.), torch.tensor([-torch.inf, 0., 2.]))
        torch.testing.assert_close(law.icdf(masked, 1.), torch.tensor([0., 2., torch.inf]))
        torch.testing.assert_close(law.icdf(masked, .5), torch.tensor([-2., 1., 4.]))

    def test_tabpfn_full_support_mode_compares_peak_densities(self):
        from TALENT.model.lib.tabpfn_v2.tabpfn.model.bar_distribution import FullSupportBarDistribution

        law = FullSupportBarDistribution(torch.arange(4.))
        weights = torch.tensor([[[.5, .4, .1], [.1, .4, .5]], [[.8, .1, .1], [.1, .1, .8]]])
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                logits = weights.log().to(dtype)
                modes = law.mode(logits)
                torch.testing.assert_close(modes.double(), torch.tensor([[1.5, 1.5], [1., 2.]]).double(),
                                           atol=3e-7, rtol=0)
                peaks = law.pdf(logits, modes)
                for point in (.5, 1., 1.5, 2.001, 2.5):
                    self.assertTrue((peaks >= law.pdf(logits, torch.full_like(modes, point))).all())

        # A narrow tail can have the highest peak even with less total mass.
        narrow = FullSupportBarDistribution(torch.tensor([-1., 0., 4., 6.]))
        self.assertEqual(narrow.mode(torch.tensor([.3, .5, .2]).log()).item(), 0.)
        repeated = FullSupportBarDistribution(torch.tensor([0., 1., 1., 2., 3.]))
        self.assertEqual(repeated.mode(torch.tensor([.1, 0., .8, .1]).log()).item(), 1.5)
        self.assertEqual(repeated.mode(torch.tensor([.1, .1, .7, .1]).log()).item(), 1.)

    def test_tabpfn_moments_with_mixed_precision(self):
        from TALENT.model.lib.tabpfn_v2.tabpfn.model.bar_distribution import FullSupportBarDistribution

        law = FullSupportBarDistribution(torch.tensor([-2., 0., 2., 4.]))
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            logits = torch.tensor([[-1., 0., 2.], [0., 1., 0.]], dtype=dtype)
            for fn in (law.mean, law.mean_of_square, law.variance):
                with self.subTest(dtype=dtype, fn=fn.__name__):
                    torch.testing.assert_close(fn(logits).double(), fn(logits.double()), atol=1e-5, rtol=1e-5)

    def test_tabpfn_pdf_does_not_update_bucket_losses(self):
        from TALENT.model.lib.tabpfn_v2.tabpfn.model.bar_distribution import FullSupportBarDistribution

        law = FullSupportBarDistribution(torch.tensor([-2., 0., 2., 4.]))
        targets = torch.tensor([-3., .5, 1., 5.], dtype=torch.float64)
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                logits = torch.tensor([[0., 1., 2.]] * 4, dtype=dtype, requires_grad=True)
                before = law.losses_per_bucket.clone()
                pdf = law.pdf(logits, targets)
                torch.testing.assert_close(law.losses_per_bucket, before)
                loss = law(logits, targets)
                torch.testing.assert_close(pdf, (-loss).exp())
                increments = torch.stack([loss[0], loss[1:3].sum(), loss[3]]).float() / 4
                torch.testing.assert_close(law.losses_per_bucket, before + increments)
                loss.mean().backward()
                self.assertTrue(logits.grad.isfinite().all())
        before = law.losses_per_bucket.clone()
        self.assertTrue(law(logits, torch.full_like(targets, torch.nan)).eq(0).all())
        torch.testing.assert_close(law.losses_per_bucket, before)

    def test_tabpfn_zero_features_and_nondefault_device(self):
        from TALENT.model.lib.tabpfn_v2.tabpfn.model.encoders import VariableNumFeaturesEncoderStep
        from TALENT.model.lib.tabpfn_v2.tabpfn.model.memory import MemoryUsageEstimator

        step = VariableNumFeaturesEncoderStep(num_features=2)
        (encoded,) = step._transform(torch.empty(3, 5, 0))
        torch.testing.assert_close(encoded, torch.zeros(3, 5, 2))
        device = torch.device("cuda:1")
        with patch("torch.cuda.get_device_properties", return_value=SimpleNamespace(total_memory=64)) as props, \
                patch("torch.cuda.memory_allocated", return_value=16) as allocated:
            free = MemoryUsageEstimator.get_max_free_memory(device, unit="b", default_gb_cpu_if_failed_to_calculate=1)
        self.assertEqual(free, 48)
        props.assert_called_once_with(device)
        allocated.assert_called_once_with(device)

    def test_limix_retrieval_order_preserves_preprocessing_seeds(self):
        from TALENT.model.lib.limix.inference.predictor import LimiXPredictor, InferenceAttentionMap, SubSampleData

        predictor = LimiXPredictor.__new__(LimiXPredictor)
        predictor.preprocess_num = 4
        predictor.seeds = list(range(8))
        retrieval = [Mock(spec=InferenceAttentionMap), SubSampleData()]
        transforms = [object() for _ in range(4)]
        for pipe in (transforms, retrieval + transforms, transforms + retrieval):
            steps = list(predictor._steps_with_seeds(1, pipe))
            self.assertEqual([seed for _, seed in steps if seed is not None], [4, 5, 6, 7])

    def test_limix_feature_retrieval_maps_groups_to_real_columns(self):
        from TALENT.model.lib.limix.inference.preprocess import SubSampleData

        for n in (1, 2):
            # Two training rows and five columns. The third group is padded,
            # and the highest-scoring token is the target, not an input.
            x = torch.arange(10.).reshape(2, 5)
            scores = torch.zeros(n, 4, 4)
            scores[:, -1] = torch.tensor([.1, .2, .3, .4])
            for budget, expected in ((1, [4]), (3, [2, 3, 4]), (10, [0, 1, 2, 3, 4])):
                step = SubSampleData("feature", features_per_group=2)
                step.fit(x, feature_attention_score=scores, subsample_ratio=budget)
                actual = step.transform(x[:n])
                np.testing.assert_array_equal(actual, torch.cat([x, x[:n]])[:, expected].numpy())
            step.fit(x[:, :1], feature_attention_score=scores[:, -2:, -2:], subsample_ratio=.5)
            self.assertEqual(step.transform(x[:n, :1]).shape, (2 + n, 1))
            with self.assertRaisesRegex(ValueError, "column groups"):
                step.fit(x, feature_attention_score=scores[:, :2, :2])

    def test_limix_mixed_retrieval_keeps_query_and_feature_axes(self):
        from TALENT.model.lib.limix.inference import inference_method as im
        from TALENT.model.lib.limix.inference.preprocess import SubSampleData

        x = torch.arange(8.).reshape(-1, 1)
        y = torch.arange(8.) % 2
        for n in (1, 2):
            feature = torch.arange(n * 4.).reshape(n, 2, 2)
            sample = torch.arange(2 * n * 8.).reshape(2, n, 8)
            step = SubSampleData("sample", "mixed")
            step.fit(x, y, feature, sample, subsample_ratio=.5)
            expected = torch.einsum("qf,fqt->qt", feature[:, -1], sample) / 2
            torch.testing.assert_close(step.attention_score, expected)

        def forward(x, y, eval_pos, task_type):
            self.assertEqual(x.shape, (1, eval_pos + 1, 1))
            self.assertEqual(y.shape, (1, eval_pos))
            return torch.ones(1, 1, 2 if task_type == "cls" else 1)

        model = Mock(device="cpu", side_effect=forward)
        model.cuda.return_value = model
        for world_size in (1, 2):
            def gather(slots, value):
                slots[:] = [value] * world_size

            with patch.object(im, "setup", return_value=(0, world_size)), patch.object(im, "DDP", return_value=model), \
                    patch.object(im.dist, "all_gather_object", side_effect=gather):
                for mode in ("AM", "DDP"):
                    runner = im.InferenceResultWithRetrieval(model, mode)
                    for task, width in (("cls", 2), ("reg", 1)):
                        out = runner.inference(x, y, x[:1], attention_score=expected[:1],
                                               retrieval_len=4, task_type=task)
                        self.assertEqual(out.shape, (1, width))
                        self.assertTrue(torch.isfinite(out).all())

    def test_limix_never_supplies_query_targets_and_keeps_caller_labels(self):
        from TALENT.model.lib.limix.model.transformer import FeaturesTransformer

        capture = Mock(return_value=torch.zeros(2, 4, 3))
        obj = SimpleNamespace(
            features_per_group=3, x_preprocess=lambda x: x, process_4_x=lambda x: x,
            encoder_x=lambda x: x, mixed_y_embedding=capture, add_embeddings=lambda x: x,
            calculate_sample_attention=True, transformer_encoder=lambda x, **kw: x,
        )
        y = torch.arange(8.).reshape(2, 4)
        original = y.clone()
        out = FeaturesTransformer.forward(obj, torch.zeros(2, 4, 4), y, eval_pos=1)
        self.assertEqual(out.shape, (2, 4, 3, 3))
        passed = capture.call_args.args[0]["data"].squeeze(-1)
        torch.testing.assert_close(passed[:, :1], original[:, :1])
        self.assertTrue(passed[:, 1:].isnan().all())
        torch.testing.assert_close(y, original)

    def test_limix_attention_dropout_follows_training_mode(self):
        from TALENT.model.lib.limix.model import layer

        x = torch.randn(1, 4, 3, 8)
        attention = torch.nn.functional.scaled_dot_product_attention
        with patch.object(torch.nn.functional, "scaled_dot_product_attention", wraps=attention) as sdpa:
            for combined in (True, False):
                net = layer.MultiheadAttention(8, 2, qkv_combined=combined, dropout=0.25)
                kv = None if combined else x
                net.eval()
                with torch.inference_mode():
                    first = net(x, kv)[0]
                    torch.testing.assert_close(first, net(x, kv)[0], rtol=0, atol=0)
                self.assertEqual(sdpa.call_args.kwargs["dropout_p"], 0.0)
                net.train()
                net(x, kv)
                self.assertEqual(sdpa.call_args.kwargs["dropout_p"], 0.25)

    def test_limix_flash_attention_dropout_follows_training_mode(self):
        from TALENT.model.lib.limix.model import layer

        qkv = torch.randn(2, 3, 3, 2, 4)
        for combined, kernel in ((True, "flash_attn_varlen_qkvpacked_func"),
                                 (False, "flash_attn_varlen_kvpacked_func")):
            net = layer.MultiheadAttention(8, 2, qkv_combined=combined, dropout=0.25)
            args = (qkv, None, None) if combined else (None, qkv[:, :, 0], qkv[:, :, 1:])
            with patch.object(layer, "HAVE_FLASH_ATTN", True), patch.object(layer, kernel, create=True) as flash:
                for training in (False, True):
                    net.train(training)
                    net.compute_attention_by_flashattn(*args)
                    self.assertEqual(flash.call_args.kwargs["dropout_p"], 0.25 if training else 0.0)

    def test_limix_cpu_dispatch_and_encoder_projection(self):
        from TALENT.model.lib.limix.model import layer
        from TALENT.model.lib.limix.model.encoders import MLPEncoder

        net = layer.MultiheadAttention(4, 2)
        x = torch.zeros(2, 1, 3, 4)
        with patch.object(layer, "HAVE_FLASH_ATTN", True), patch.object(
            net, "compute_attention_by_flashattn", side_effect=AssertionError("CUDA-only path")
        ):
            self.assertEqual(net(x)[0].shape, x.shape)
        projected = MLPEncoder(4, 6)({"data": x[:, 0], "nan_encoding": x[:, 0]})
        self.assertEqual(projected["data"].shape, (2, 3, 6))

    def test_realmlp_applies_each_weight_decay_factor_once(self):
        from TALENT.model.lib.realmlp.optim.optimizers import OptimizerBase

        weight = torch.nn.Parameter(torch.ones(1))
        weight.hyper_factors = {"lr": 2., "wd": 3.}
        weight.context = SimpleNamespace(scope=None)
        hp = SimpleNamespace(register_hyper=lambda *args, default: lambda: default)
        opt = torch.optim.SGD([weight], lr=.1)
        wrapper = OptimizerBase(opt, [("lr", "lr", .1), ("wd", None, .01)], hp)
        wrapper.step()
        torch.testing.assert_close(weight.detach(), torch.tensor([1. - (.1 * 2) * (.01 * 3)]))

    def test_dnnr_scaling_gradient_matches_finite_differences(self):
        from TALENT.model.lib.dnnr.dnnr import LearnedScaling

        estimator = LearnedScaling()
        x = np.array([[1., 1.], [1., 2.], [0., 2.], [-1., 3.], [3., 1.]])
        y = np.array([3., 2., 4., 1., 5.])
        scales = np.array([[1., 2.]])

        def loss_and_gradient(s):
            return estimator._get_gradient(s, x, y, np.zeros(2), np.array([1.]))

        _, actual = loss_and_gradient(scales)
        eps = 1e-5
        expected = [(loss_and_gradient(scales + eps * v)[0] - loss_and_gradient(scales - eps * v)[0]) / (2 * eps)
                    for v in np.eye(2)]
        np.testing.assert_allclose(actual, np.ravel(expected), atol=1e-5)

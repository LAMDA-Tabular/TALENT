"""Every registered method follows the same interface, configuration and naming rules."""
import importlib.util
import inspect
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import TALENT
from TALENT.model.method_names import METHOD_DISPLAY_NAMES
from TALENT.model.method_registry import METHOD_REGISTRY

CONFIGS = Path(TALENT.__file__).parent / "configs"
SPACE_TYPES = {"int", "uniform", "loguniform", "categorical"}


def config(kind, name):
    return json.loads((CONFIGS / kind / f"{name}.json").read_text(encoding="utf-8"))


class MethodContractTest(unittest.TestCase):
    def test_interface(self):
        for name, spec in METHOD_REGISTRY.items():
            with self.subTest(method=name):
                cls = spec.get_class()
                self.assertEqual(list(inspect.signature(cls.__init__).parameters)[:3], ["self", "args", "is_regression"])
                self.assertEqual(list(inspect.signature(cls.fit).parameters)[:5], ["self", "data", "info", "train", "config"])
                self.assertEqual(list(inspect.signature(cls.predict).parameters)[:4], ["self", "data", "info", "model_name"])
                self.assertEqual(list(inspect.signature(cls.construct_model).parameters)[1], "model_config")

    def test_names_and_configurations(self):
        for name, spec in METHOD_REGISTRY.items():
            with self.subTest(method=name):
                self.assertIn(name, METHOD_DISPLAY_NAMES)
                self.assertEqual(list(config("default", name)), [name])
                self.assertEqual(list(config("opt_space", name)), [name])
                self.assertIn("model", config("default", name)[name])

    def test_tabpfn_release_and_training_limit(self):
        for name, version, limit in (("tabpfn_v2_5", "V2_5", 100_000), ("tabpfn_v2_6", "V2_6", 50_000)):
            with self.subTest(method=name), tempfile.TemporaryDirectory() as path:
                args = TALENT.build_args(name, device="cpu", save_path=path)
                method = METHOD_REGISTRY[name].get_class()(args, is_regression=False)
                self.assertEqual(method.MODEL_VERSION, version)
                self.assertFalse(method.ALLOW_UNPINNED_FALLBACK)
                self.assertEqual(method.resolve_sample_size(120_000), limit)
                args.config["general"]["sample_size"] = 80_000
                self.assertEqual(method.resolve_sample_size(120_000), 80_000)

    @unittest.skipUnless(importlib.util.find_spec("psutil"), "TabSwift requires psutil")
    def test_tabswift_local_checkpoint_needs_no_hub_client(self):
        with tempfile.TemporaryDirectory() as path, patch.dict(sys.modules, {"huggingface_hub": None}):
            checkpoint = Path(path) / "swift.ckpt"
            checkpoint.touch()
            args = TALENT.build_args("tabswift", device="cpu", save_path=path)
            args.config["general"]["model_path"] = str(checkpoint)
            for regression in (False, True):
                with self.subTest(regression=regression):
                    method = METHOD_REGISTRY["tabswift"].get_class()(args, is_regression=regression)
                    method.construct_model()
                    self.assertEqual(method.resolved_checkpoint, str(checkpoint))
                    self.assertFalse(method.model.allow_auto_download)

    @unittest.skipUnless(importlib.util.find_spec("psutil"), "TabSwift requires psutil")
    def test_tabswift_cpu_batches_and_nested_class_groups(self):
        import torch
        from unittest.mock import patch
        from TALENT.model.lib.tabswift.model.learning import ICLearning
        from TALENT.model.lib.tabswift.preprocessing import FeatureShuffler

        self.assertEqual(FeatureShuffler(4, method="none").shuffle(3), [[0, 1, 2, 3]])
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(7)
            learner = ICLearning(3, 8, 1, 2, 16, register_tokens=2).eval()
            # In production the register values come from the checkpoint.
            learner.tf_icl.register_token_values.zero_()
            for classes in (3, 10):
                rows = torch.randn(2, classes + 2, 8)
                original = rows.clone()
                y = torch.arange(classes).repeat(2, 1)
                with patch("torch.autocast", side_effect=AssertionError("unexpected autocast")):
                    probs = learner(rows, y, device="cpu", use_amp=False, return_logits=False)
                torch.testing.assert_close(rows, original)
                self.assertEqual(probs.shape, (2, 2, classes))
                torch.testing.assert_close(probs.sum(-1), torch.ones(2, 2))

    def test_search_spaces(self):
        for name, spec in METHOD_REGISTRY.items():
            with self.subTest(method=name):
                space = config("opt_space", name)[name].get("model", {})
                if not spec.supports_hpo or name == "dummy":
                    continue
                self.assertTrue(space)
                for key, rule in space.items():
                    if isinstance(rule, list) and isinstance(rule[0], str):
                        kind = rule[0].lstrip("?")
                        if kind in SPACE_TYPES and kind != "categorical":
                            low, high = rule[-2:]
                            self.assertLessEqual(low, high, key)


if __name__ == "__main__":
    unittest.main()

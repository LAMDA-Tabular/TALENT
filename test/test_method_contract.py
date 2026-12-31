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


class CheckpointAccessTest(unittest.TestCase):
    @staticmethod
    def _checkpoint(*, legacy=False):
        from io import BytesIO
        import torch

        stream = BytesIO()
        torch.save({"weight": torch.arange(3)}, stream, _use_new_zipfile_serialization=not legacy)
        return stream.getvalue()

    def test_checkpoint_container_validation(self):
        from zipfile import ZipFile
        from TALENT.model.lib.tabpfn_checkpoint import checkpoint_available, save_checkpoint_response

        with tempfile.TemporaryDirectory() as work:
            target = Path(work) / "model.ckpt"
            with ZipFile(target, "w") as archive:
                archive.writestr("other.txt", b"unrelated")
            self.assertFalse(checkpoint_available(target))
            for legacy in (True, False):
                content = self._checkpoint(legacy=legacy)
                save_checkpoint_response(target, content, {"Content-Length": str(len(content))})
                self.assertTrue(checkpoint_available(target))
                for headers, body in (({}, b'{"error":"unavailable"}'), ({}, b"service unavailable"),
                                      ({"Content-Type": "application/problem+json"}, content),
                                      ({"Content-Type": "text/html; charset=utf-8"}, content)):
                    with self.assertRaises(OSError):
                        save_checkpoint_response(target, body, headers)
                    self.assertEqual(target.read_bytes(), content)

    def test_hub_defaults_and_offline_cache(self):
        import os
        from unittest.mock import Mock
        from TALENT.model.method_registry import download_from_hf_hub

        hub = Mock()
        flags = {"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0", "HF_TOKEN": "dummy"}
        with patch.dict(sys.modules, {"huggingface_hub": hub}), patch.dict(os.environ, flags):
            download_from_hf_hub("demo/public", "weights", revision="v1")
            hub.hf_hub_download.assert_called_once_with(repo_id="demo/public", filename="weights", revision="v1")
            for flag in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
                with self.subTest(flag=flag), patch.dict(os.environ, {flag: "yes"}):
                    download_from_hf_hub("demo/weights")
                    hub.snapshot_download.assert_called_with(
                        repo_id="demo/weights", revision=None, local_files_only=True, token=False
                    )
                    hub.try_to_load_from_cache.return_value = "/cache/file"
                    self.assertEqual(download_from_hf_hub("demo/weights", "file", revision="v1"), "/cache/file")
                    hub.try_to_load_from_cache.assert_called_with(
                        repo_id="demo/weights", revision="v1", filename="file"
                    )
                    for missing in (None, object()):
                        hub.try_to_load_from_cache.return_value = missing
                        with self.assertRaises(FileNotFoundError):
                            download_from_hf_hub("demo/weights", "file")
                    self.assertEqual(hub.hf_hub_download.call_count, 1)

    def test_tabicl_offline_after_import(self):
        import os
        from unittest.mock import Mock
        from TALENT.model.lib.tabicl.classifier import TabICLClassifier

        hub = Mock()
        model = TabICLClassifier(allow_auto_download=True)
        with patch.dict(sys.modules, {"huggingface_hub": hub}), patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}):
            hub.try_to_load_from_cache.return_value = None
            with self.assertRaises(FileNotFoundError):
                model._load_model()
            hub.try_to_load_from_cache.return_value = "/cache/model"
            with patch("torch.load", side_effect=EOFError) as read, self.assertRaises(EOFError):
                model._load_model()
            read.assert_called_once_with(Path("/cache/model"), map_location="cpu", weights_only=True)
            hub.hf_hub_download.assert_not_called()

    def test_tabpfn_v2_offline_hit_and_miss(self):
        import os
        import traceback
        from unittest.mock import Mock
        from TALENT.model.lib.tabpfn_v2.tabpfn.model import loading

        hub = Mock()
        with tempfile.TemporaryDirectory() as work, patch.dict(sys.modules, {"huggingface_hub": hub}), \
                patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}), patch.object(loading, "_try_direct_downloads") as direct:
            target = Path(work) / "tabpfn-v2-classifier.ckpt"
            cfg = target.with_name("config.json")
            cfg.write_text("existing", encoding="utf-8")
            hub.try_to_load_from_cache.side_effect = FileNotFoundError("dummy-private-url")
            failed = loading.download_model(target, version="v2", which="classifier")
            self.assertIsInstance(failed, list)
            self.assertNotIn("dummy-private-url", "".join(traceback.format_exception(failed[0])))
            hub.try_to_load_from_cache.assert_called_once()
            hub.hf_hub_download.assert_not_called()
            direct.assert_not_called()
            self.assertFalse(target.exists())
            cached = Path(work) / "hub" / target.name
            cached.parent.mkdir()
            fixture = self._checkpoint()
            cached.write_bytes(fixture)
            hub.try_to_load_from_cache.side_effect = None
            hub.try_to_load_from_cache.return_value = str(cached)
            target.write_bytes(b"PK")
            self.assertEqual(loading.download_model(target, version="v2", which="classifier"), "ok")
            hub.hf_hub_download.assert_not_called()
            self.assertEqual(cached.read_bytes(), fixture)
            self.assertEqual(cfg.read_text(encoding="utf-8"), "existing")
            self.assertEqual(target.read_bytes(), fixture)
            hub.try_to_load_from_cache.reset_mock()
            self.assertEqual(loading.download_model(target, version="v2", which="classifier"), "ok")
            hub.try_to_load_from_cache.assert_not_called()
            hub.hf_hub_download.assert_not_called()
            direct.assert_not_called()

    def test_direct_checkpoint_timeouts_leave_no_cache(self):
        import os
        import requests
        from TALENT.model.lib.tabpfn.utils import load_model_workflow
        from TALENT.model.models.hyperfast import HyperFastClassifier

        flags = {"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"}
        with tempfile.TemporaryDirectory() as work, patch.dict(os.environ, flags), patch("requests.get") as get:
            model = object.__new__(HyperFastClassifier)
            for error in (requests.ConnectTimeout, requests.ReadTimeout):
                get.side_effect = error
                for download in (lambda: load_model_workflow(0, 42, "", work),
                                 lambda: model._download_model("mocked", Path(work) / "hyperfast.ckpt")):
                    with self.assertRaises(error):
                        download()
                    self.assertEqual(get.call_args.kwargs["timeout"], (10, 120))
                    self.assertFalse(list(Path(work).rglob("*")))
            self.assertEqual(get.call_count, 4)

    def test_tabpfn_failed_downloads_do_not_poison_cache(self):
        import os
        from TALENT.model.lib.tabpfn.utils import load_model_workflow
        from TALENT.model.lib.tabpfn_v2.tabpfn.model import loading

        flags = {"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"}
        with tempfile.TemporaryDirectory() as work, patch.dict(os.environ, flags), patch("requests.get") as get:
            get.return_value.status_code = 503
            get.return_value.content = b"temporary failure"
            for _ in range(2):
                with self.assertRaisesRegex(OSError, "503"):
                    load_model_workflow(0, 42, "", work)
            self.assertEqual(get.call_count, 2)
            self.assertFalse(list(Path(work).rglob("*.cpkt")))
            target = Path(work) / "tabpfn-v2-regressor.ckpt"
            def broken_download(*, filename, local_dir, **kwargs):
                path = Path(local_dir) / filename
                path.write_bytes(b"PK")
                return str(path)

            from unittest.mock import Mock
            hub = Mock()
            hub.hf_hub_download.side_effect = broken_download
            with patch.dict(sys.modules, {"huggingface_hub": hub}), \
                    patch.object(loading.urllib.request, "urlopen") as urlopen:
                response = urlopen.return_value.__enter__.return_value
                response.status = 200
                response.headers = {"Content-Length": "15"}
                for content in (b"", b"partial", b"PK\x03\x04" + bytes(11)):
                    response.read.return_value = content
                    self.assertNotEqual(loading.download_model(target, version="v2", which="regressor"), "ok")
                    self.assertFalse(target.exists())
                response.headers = {}
                response.read.return_value = self._checkpoint()
                target.write_bytes(b"previous")
                with patch("os.fsync", side_effect=OSError("disk full")):
                    self.assertNotEqual(loading.download_model(target, version="v2", which="regressor"), "ok")
                self.assertEqual(target.read_bytes(), b"previous")
                self.assertFalse(list(Path(work).glob(".talent-tmp-*")))
                self.assertEqual(hub.hf_hub_download.call_count, 4)

    def test_tabpfn_json_error_is_not_a_cached_checkpoint(self):
        import os
        from unittest.mock import Mock
        from TALENT.model.lib.tabpfn_v2.tabpfn.model import loading

        flags = {"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"}
        hub = Mock()
        with tempfile.TemporaryDirectory() as work, patch.dict(os.environ, flags), \
                patch.dict(sys.modules, {"huggingface_hub": hub}), \
                patch.object(loading.urllib.request, "urlopen") as urlopen:
            target = Path(work) / "tabpfn-v2-classifier.ckpt"
            error = b'{"error":"unavailable"}'
            hub.hf_hub_download.side_effect = OSError
            response = urlopen.return_value.__enter__.return_value
            response.status = 200
            response.headers = {"Content-Type": "application/json"}
            response.read.return_value = error
            self.assertNotEqual(loading.download_model(target, version="v2", which="classifier"), "ok")
            self.assertFalse(target.exists())
            target.write_bytes(error)
            hub.try_to_load_from_cache.return_value = str(target)
            with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}):
                self.assertNotEqual(loading.download_model(target, version="v2", which="classifier"), "ok")
            self.assertEqual(urlopen.call_count, 1)

    def test_hyperfast_retries_incomplete_checkpoint_and_reuses_valid_file(self):
        import os
        from types import SimpleNamespace
        from TALENT.model.models import hyperfast

        flags = {"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"}
        with tempfile.TemporaryDirectory() as work, patch.dict(os.environ, flags), \
                patch.object(hyperfast, "HyperFast"), patch.object(hyperfast.requests, "get") as get:
            target = Path(work) / "cache" / "hyperfast.ckpt"
            cfg = SimpleNamespace(model_path=str(target), model_url="mocked", device="cpu")
            model = object.__new__(hyperfast.HyperFastClassifier)
            response = get.return_value
            response.status_code = 200
            fixture = self._checkpoint()
            response.headers = {"Content-Length": str(len(fixture) + 1)}
            response.content = fixture
            with self.assertRaisesRegex(OSError, "Incomplete"):
                model._initialize_model(cfg)
            self.assertFalse(target.exists())
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(b"PK")
            response.headers = {}
            with patch("os.fsync", side_effect=OSError("disk full")), self.assertRaises(OSError):
                model._initialize_model(cfg)
            self.assertEqual(target.read_bytes(), b"PK")
            self.assertFalse(list(target.parent.glob(".talent-tmp-*")))
            model._initialize_model(cfg)
            self.assertEqual(target.read_bytes(), fixture)
            with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}):
                model._initialize_model(cfg)
            self.assertEqual(get.call_count, 3)

    def test_tabpfn_v2_online_download_preserves_sibling_config(self):
        import os
        from unittest.mock import Mock
        from TALENT.model.lib.tabpfn_v2.tabpfn.model import loading

        fixture = self._checkpoint()

        def download(*, filename, local_dir, **kwargs):
            path = Path(local_dir) / filename
            path.write_bytes(fixture)
            return str(path)

        flags = {"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"}
        for fallback in (False, True):
            hub = Mock()
            hub.hf_hub_download.side_effect = OSError() if fallback else download
            with self.subTest(fallback=fallback), tempfile.TemporaryDirectory() as work, \
                    patch.dict(sys.modules, {"huggingface_hub": hub}), patch.dict(os.environ, flags), \
                    patch.object(loading.urllib.request, "urlopen") as urlopen:
                response = urlopen.return_value.__enter__.return_value
                response.status = 200
                response.headers = {}
                response.read.return_value = fixture
                target = Path(work) / "tabpfn-v2-regressor.ckpt"
                cfg = target.with_name("config.json")
                cfg.write_bytes(b"existing")
                self.assertEqual(loading.download_model(target, version="v2", which="regressor"), "ok")
                self.assertEqual(target.read_bytes(), fixture)
                self.assertEqual(cfg.read_bytes(), b"existing")
                self.assertEqual(hub.hf_hub_download.call_count, 1)
                self.assertEqual(urlopen.call_count, int(fallback))
                if fallback:
                    self.assertEqual(urlopen.call_args.kwargs["timeout"], 120)

    def test_offline_misses_never_use_direct_weight_urls(self):
        import os
        from TALENT.model.lib.tabpfn.utils import load_model_workflow
        from TALENT.model.models.hyperfast import HyperFastClassifier

        with tempfile.TemporaryDirectory() as work, patch.dict(os.environ, {"TRANSFORMERS_OFFLINE": "ON"}), \
                patch("requests.get") as request:
            with self.assertRaisesRegex(FileNotFoundError, "offline"):
                load_model_workflow(0, 42, "", work)
            with self.assertRaisesRegex(FileNotFoundError, "offline"):
                HyperFastClassifier._download_model(None, "https://example.invalid", Path(work) / "weights")
            request.assert_not_called()

    def test_weight_hint_omits_provider_details(self):
        import traceback
        from TALENT.model.method_registry import weights_download_hint

        with self.assertRaises(RuntimeError) as caught, weights_download_hint("tabpfn_v3"):
            raise ConnectionError("dummy-private-url")
        message = "".join(traceback.format_exception(caught.exception))
        self.assertIn("HF_HUB_CACHE", message)
        self.assertNotIn("dummy-private-url", message)
        with self.assertRaisesRegex(ValueError, "configuration"), weights_download_hint("tabpfn_v3"):
            raise ValueError("configuration")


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

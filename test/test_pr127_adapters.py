"""Offline regression checks for optional estimators and their packaged defaults."""

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import TALENT
from TALENT.model.methods import firepfn


class AdapterTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)

    def method(self, name, general=None, regression=False):
        config = None if general is None else {"general": general}
        args = TALENT.build_args(name, device="cpu", save_path=self.path, config=config)
        return TALENT.get_method_spec(name).get_class()(args, regression)

    def test_firepfn_rejects_unverified_bytes_before_backend_use(self):
        source = self.path / "fire-pfn.ckpt"
        source.write_bytes(b"fixture")
        factory = Mock()
        modules = {"firepfn": SimpleNamespace(FirePFNClassifier=factory),
                   "firepfn.encoding": SimpleNamespace(make_dataframe_classifier=lambda x: x)}
        with patch.dict(sys.modules, modules), patch.object(firepfn, "download_from_hf_hub",
                                                          return_value=source) as fetch:
            for general in ({"model_path": str(source)}, {}, {"revision": "main"}):
                method = self.method("firepfn", general)
                method.args.device = SimpleNamespace(type="cuda")
                with self.assertRaises(ValueError):
                    method.construct_model()
            factory.assert_not_called()
            fetch.assert_called_once()
            with patch.object(firepfn, "_CHECKPOINT_BYTES", 2):
                with self.assertRaisesRegex(ValueError, "size"):
                    firepfn._verified_release(source)
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            with patch.object(firepfn, "_CHECKPOINT_SHA256", digest):
                method = self.method("firepfn", {"model_path": str(source)})
                method.args.device = SimpleNamespace(type="cuda")
                method.construct_model()
                source.write_bytes(b"changed")
                snapshot = Path(factory.call_args.args[0])
                self.assertEqual(snapshot.read_bytes(), b"fixture")
                with self.assertRaises(ValueError):
                    method.construct_model()
                factory.assert_called_once()

    def test_ftfm_local_directory_never_downloads_missing_files(self):
        fetch, factory = Mock(), Mock()
        modules = {"ftfm.ensemble": SimpleNamespace(FTFMEnsembleClassifier=factory),
                   "ftfm.hub": SimpleNamespace(download_checkpoint=fetch)}
        with patch.dict(sys.modules, modules):
            method = self.method("ftfm", {"model_path": str(self.path)})
            for filename in ("config.json", "model.safetensors"):
                file = self.path / filename
                file.touch()
                with self.assertRaises(FileNotFoundError):
                    method.construct_model()
                file.unlink()
            factory.assert_not_called()
            for filename in ("config.json", "model.safetensors"):
                (self.path / filename).touch()
            method.construct_model()
            self.assertFalse(factory.call_args.kwargs["allow_auto_download"])
            fetch.assert_not_called()

    def test_tabdpt_turbo_path_preserves_defaults_and_overrides(self):
        factory = Mock()
        backend = SimpleNamespace(TabDPTClassifier=factory, TabDPTRegressor=factory)
        with patch.dict(sys.modules, tabdpt=backend), patch(
            "TALENT.model.methods.tabdpt.version", return_value="1.2.0"
        ):
            for reg in (False, True):
                default = self.method("tabdpt_turbo", regression=reg)
                default.construct_model()
                kwargs = factory.call_args.kwargs.copy()
                for key in ("model_path", "model_weight_path"):
                    method = self.method("tabdpt_turbo", {key: "file"}, reg)
                    method.construct_model()
                    self.assertEqual(method._predict_kwargs, default._predict_kwargs)
                    self.assertEqual(factory.call_args.kwargs, dict(kwargs, model_weight_path="file"))
                custom = self.method("tabdpt_turbo", dict(context_size=123, n_ensembles=3, compile=True), reg)
                custom.construct_model()
                self.assertEqual(custom._predict_kwargs["n_ensembles"], 3)
                self.assertEqual(custom._predict_kwargs["context_size"], 123)
                self.assertTrue(factory.call_args.kwargs["compile"])

    def test_tabpfn26_path_preserves_ensemble_size(self):
        factory = Mock()
        modules = {"tabpfn": SimpleNamespace(TabPFNClassifier=factory, TabPFNRegressor=factory),
                   "tabpfn.constants": SimpleNamespace(ModelVersion=SimpleNamespace(V2_6="2.6"))}
        with patch.dict(sys.modules, modules):
            for reg in (False, True):
                for general, count in [(None, 8), ({"model_path": "file"}, 8), ({"n_estimators": 3}, 3)]:
                    self.method("tabpfn_v2_6", general, reg).construct_model()
                    call = factory.create_default_for_version.call_args
                    self.assertEqual(call.args, ("2.6",))
                    self.assertEqual(call.kwargs["n_estimators"], count)

    def test_tabswift_counts_the_views_created_by_fit(self):
        method = self.method("tabswift")
        method.model = Mock()
        method.model.ensemble_generator_.class_shift_offsets_ = {"none": [0, 1], "power": [0, 1]}
        method._fit_model(np.zeros((4, 1)), np.arange(4) % 2)
        self.assertEqual(method.fitted_n_estimators, 4)

    def test_histogram_early_stopping_uses_actual_fold(self):
        for y in (np.arange(30) % 6, np.array([1] + [0] * 29)):
            task = "binclass" if y.max() == 1 else "multiclass"
            info = dict(task_type=task, n_num_features=1, n_cat_features=0)
            X = np.arange(30, dtype=float)[:, None]
            train = (dict(train=X, val=X), None, dict(train=y, val=y))
            options = dict(max_iter=3, early_stopping=True)
            args = TALENT.build_args("HistGradientBoosting", config=dict(model=options, fit={}),
                                     device="cpu", save_path=self.path)
            method = TALENT.get_method_spec("HistGradientBoosting").get_class()(args, False)
            with self.assertWarnsRegex(UserWarning, "early stopping"):
                method.fit(train, info)
            self.assertFalse(method.model.do_early_stopping_)
            self.assertTrue(args.config["model"]["early_stopping"])
            self.assertTrue(np.isfinite(method.predict((dict(test=X), None, dict(test=y)),
                                                       info, "best-val")[-1]).all())
            method.y = {"train": np.arange(30) % 3}
            method.construct_model()
            self.assertTrue(method.model.early_stopping)
            method.construct_model(dict(early_stopping=True, validation_fraction=None))
            self.assertTrue(method.model.early_stopping)

"""Offline checks for iLTM checkpoint selection and reporting."""

import hashlib
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import optuna

import TALENT
from TALENT.api import _try_load_method_config
from TALENT.model.utils import tune_hyper_parameters


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.local = self.path / "rtr.pth"
        self.local.write_bytes(b"local")

    def test_conflicting_local_checkpoint_is_rejected(self):
        for config in ({"general": {"model_path": str(self.local)}},
                       {"model": {"checkpoint": str(self.local)}}):
            config.setdefault("model", {})["checkpoint_mix"] = "default"
            args = TALENT.build_args("iltm", device="cpu", save_path=self.path, config=config)
            method = TALENT.get_method_spec("iltm").get_class()(args, False)
            with self.assertRaisesRegex(ValueError, "checkpoint_mix"):
                method.construct_model()

    def test_mixed_run_reports_only_fitted_members_in_order(self):
        other = self.path / "cbrconcat.pth"
        other.write_bytes(b"other")
        members = [other, self.local, other]

        class Backend:
            def __init__(self, checkpoint_mix, **kwargs):
                self.checkpoint_mix = checkpoint_mix
                self.checkpoint = members[0]

            def fit(self, X, y, eval_set):
                self.predictor_configs_ = [{"checkpoint": path} for path in members]
                self.predictors_ = [object() for _ in members]

            def predict_proba(self, X):
                return np.tile([0.6, 0.4], (len(X), 1))

        backend = SimpleNamespace(iLTMClassifier=Backend, iLTMRegressor=Backend)
        def split(*parts):
            return ({p: np.arange(24).reshape(12, 2) for p in parts}, None,
                    {p: np.arange(12) % 2 for p in parts})

        info = dict(task_type="binclass", n_num_features=2, n_cat_features=0)
        with patch.dict("sys.modules", iltm=backend):
            result = TALENT.run("iltm", split("train", "val"), split("test"), info,
                                config={"model": {"checkpoint_mix": "default"}},
                                save_path=self.path, device="cpu", measure=True, hash_checkpoint=True)
        record = result.measurements["seeds"][0]
        for source in (result.provenance, record):
            self.assertEqual(source["fitted_n_estimators"], len(members))
            self.assertIsNone(source["checkpoint"])
            self.assertEqual(source["checkpoint_members"], list(map(str, members)))
        self.assertIsNone(record["checkpoint_sha256"])
        self.assertEqual(record["checkpoint_members_sha256"],
                         [hashlib.sha256(p.read_bytes()).hexdigest() for p in members])

    def test_tuning_respects_local_file_and_samples_only_active_choices(self):
        _, spaces = _try_load_method_config("iltm")
        original = deepcopy(spaces)

        def capture(args, info, data, direction, sample, *rest):
            study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
            for _ in range(10):
                trial = study.ask()
                config = sample(trial)
                candidates.append((config, trial.params))
                study.tell(trial, 0.0)
            return candidates[0][0]

        for supplied in (None, {"general": {"model_path": str(self.local), "n_estimators": 1},
                                "model": {"n_ensemble": 12}},
                         {"model": {"checkpoint": str(self.local)}}):
            candidates = []
            args = TALENT.build_args("iltm", device="cpu", config=supplied, save_path=self.path)
            with patch("TALENT.benchmark.study.optimize_candidates", capture):
                tune_hyper_parameters(args, spaces, (None, None, {"train": np.arange(20)}),
                                      {"task_type": "binclass"}, score_candidate=lambda *_: 0.0)
            self.assertEqual(original, spaces)
            if supplied is None:
                self.assertEqual({p["checkpoint_mix"] for _, p in candidates}, {None, "default"})
            for config, params in candidates:
                if supplied and "general" in supplied:
                    self.assertNotIn("n_ensemble", params)
                    self.assertEqual(config["model"]["n_ensemble"], 1)
                else:
                    self.assertIn("n_ensemble", params)
                if supplied:
                    self.assertEqual(config["general"]["model_path"], str(self.local))
                    self.assertNotIn("checkpoint_mix", params)
                    self.assertNotIn("checkpoint_mix", config["model"])
                single = supplied is None and params["checkpoint_mix"] is None
                self.assertEqual("checkpoint" in params, single)
                self.assertEqual("checkpoint" in config["model"], single)

    def test_explicit_mix_is_fixed_in_every_trial(self):
        _, spaces = _try_load_method_config("iltm")
        other = self.path / "cbrconcat.pth"
        other.write_bytes(b"other")
        recipe = [str(other), str(self.local), str(other)]
        config = {"model": {"checkpoint_mix": recipe}, "general": {"n_estimators": 3}}
        original = deepcopy(config)
        args = TALENT.build_args("iltm", device="cpu", config=config, save_path=self.path)

        def capture(args, info, data, direction, sample, *rest):
            study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
            for _ in range(5):
                trial = study.ask()
                candidate = sample(trial)
                self.assertEqual(candidate["model"]["checkpoint_mix"], recipe)
                self.assertNotIn("checkpoint", candidate["model"])
                self.assertTrue({"checkpoint_mix", "checkpoint", "n_ensemble"}.isdisjoint(trial.params))
                study.tell(trial, 0.0)
            return candidate

        with patch("TALENT.benchmark.study.optimize_candidates", capture):
            tune_hyper_parameters(args, spaces, (None, None, {"train": np.arange(20)}),
                                  {"task_type": "binclass"}, score_candidate=lambda *_: 0.0)
        self.assertEqual(config, original)
        self.assertEqual(args.config["model"]["checkpoint_mix"], recipe)

    def test_invalid_recipe_fails_before_backend_import(self):
        for recipe, error in [([], ValueError), ([str(self.path / "missing.pth")], FileNotFoundError)]:
            args = TALENT.build_args("iltm", device="cpu", save_path=self.path,
                                     config={"model": {"checkpoint_mix": recipe}})
            method = TALENT.get_method_spec("iltm").get_class()(args, False)
            with self.assertRaises(error):
                method.construct_model()

    def test_checkpoint_contents_affect_cv_identity(self):
        from TALENT.benchmark.checkpoint import run_identity

        def identity(config):
            return run_identity(TALENT.get_method_spec("iltm"), (), (), dict(device="cpu", config=config),
                                self.path / "run")

        path = str(self.local)
        for config in ({"general": {"model_path": path}}, {"model": {"checkpoint": path}},
                       {"model": {"checkpoint_mix": [path, path]}}):
            self.local.write_bytes(b"first")
            before = identity(config)
            self.local.write_bytes(b"other")
            self.assertNotEqual(before, identity(config))

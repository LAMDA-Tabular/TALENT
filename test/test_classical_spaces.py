import json
import tempfile
import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import optuna

import TALENT
from TALENT.api import _try_load_method_config
from TALENT.model.utils import tune_hyper_parameters


class ClassicalSearchSpaceTests(unittest.TestCase):
    def candidates(self, name, *, configure=None):
        _, spaces = _try_load_method_config(name)
        if configure:
            configure(spaces[name])
        before = deepcopy(spaces)
        candidates = []

        def capture(args, info, data, direction, sample, *rest):
            study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
            for _ in range(20):
                trial = study.ask()
                config = sample(trial)
                json.dumps(config, allow_nan=False)
                candidates.append((config, trial))
                study.tell(trial, 0.0)
            return candidates[0][0]

        with tempfile.TemporaryDirectory() as path, patch(
            "TALENT.benchmark.study.optimize_candidates", capture
        ):
            args = TALENT.build_args(name, save_path=path, device="cpu", num_policy="none")
            data = (None, None, {"train": np.arange(17)})
            tune_hyper_parameters(args, spaces, data, {"task_type": "binclass"},
                                  score_candidate=lambda *_: 0.0)
        self.assertEqual(spaces, before)
        return candidates

    def test_logreg_spends_one_trial_on_the_unpenalized_fit(self):
        for i, (config, trial) in enumerate(self.candidates("LogReg")):
            model = config["model"]
            self.assertEqual(model["max_iter"], 5000)
            if i == 1:
                self.assertIsNone(model["penalty"])
                self.assertNotIn("C", trial.params)
            else:
                self.assertEqual(trial.distributions["C"].low, 1e-5)
                self.assertEqual(trial.distributions["C"].high, 10000)
                self.assertGreater(model["C"], 0)
                self.assertTrue(trial.distributions["C"].log)

    def test_unpenalized_candidate_fits_without_changing_saved_config(self):
        from TALENT.model.classical_methods.logreg import LogRegMethod

        candidate, _ = self.candidates("LogReg")[1]
        stored = deepcopy(candidate)
        with tempfile.TemporaryDirectory() as path:
            args = TALENT.build_args("LogReg", save_path=path, device="cpu")
            method = LogRegMethod(args, is_regression=False)
            method.construct_model(candidate["model"])
            method.model.fit(np.arange(8).reshape(-1, 1), np.arange(8) % 2)
            self.assertEqual(method.model.C, float("inf"))
        self.assertEqual(candidate, stored)
        json.dumps(candidate, allow_nan=False)

    def test_forest_preserves_sampled_depth_and_feature_fraction(self):
        for config, trial in self.candidates("RandomForest"):
            for name in ("max_depth", "max_features"):
                self.assertEqual(config["model"][name], trial.params[name])

    def test_legacy_forest_search_keeps_depth_twelve(self):
        def legacy(space):
            space["model"].pop("max_depth")
            space["model"].pop("max_features")

        for config, _ in self.candidates("RandomForest", configure=legacy):
            self.assertEqual(config["model"]["max_depth"], 12)
            self.assertNotIn("max_features", config["model"])

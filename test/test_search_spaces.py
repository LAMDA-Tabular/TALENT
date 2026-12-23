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


class SearchSpaceTests(unittest.TestCase):
    def candidates(self, name, *, inner_rows=None, configure=None):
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
                                  score_candidate=lambda *_: 0.0, min_train_rows=inner_rows)
        self.assertEqual(spaces, before)
        return candidates

    def test_knn_respects_outer_and_inner_training_sizes(self):
        for inner, high in [(None, 17), (8, 8), (40, 17)]:
            for config, trial in self.candidates("knn", inner_rows=inner):
                self.assertEqual(trial.distributions["n_neighbors"].high, high)
                self.assertLessEqual(config["model"]["n_neighbors"], high)

    def test_disabled_encoding_only_samples_explicit_bin_searches(self):
        for config, trial in self.candidates("knn"):
            self.assertNotIn("n_bins", trial.params)
            self.assertIn("n_bins", config["fit"])

        def explicit(space):
            space["fit"]["n_bins"] = ["int", 3, 5]

        for config, trial in self.candidates("knn", configure=explicit):
            self.assertEqual(config["fit"]["n_bins"], trial.params["n_bins"])

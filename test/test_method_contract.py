"""Every registered method follows the same interface, configuration and naming rules."""
import inspect
import json
from pathlib import Path
import unittest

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

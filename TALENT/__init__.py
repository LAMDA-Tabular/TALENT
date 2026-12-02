"""TALENT — A Tabular Analytics and Learning Toolbox.

Two ways to use TALENT:

1. **CLI scripts** (from the checkout root):

   .. code-block:: bash

       python test/train_model_deep.py --model_type tabpfn_v3
       python test/train_model_classical.py --model_type catboost

2. **Python API**:

   .. code-block:: python

       import TALENT
       from TALENT.model.lib.data import get_dataset

       train_val, test, info = get_dataset("bank", "./example_datasets")
       result = TALENT.run("LogReg", train_val, test, info)
       print(result.metrics, result.metric_names)

       # Evaluate five folds on the dataset's training and validation rows:
       cv_result = TALENT.cross_validate_from_dataset("LogReg", "bank", "./example_datasets", cv=5)

       # Introspect:
       spec = TALENT.get_method_spec("tabpfn_v3")
       print(spec.cat_policy, spec.supports_hpo, spec.train_row_limit)

       # Enumerate available methods:
       for s in TALENT.list_methods(architecture=TALENT.Architecture.DEEP):
           print(s.name)

Both surfaces share a single :class:`MethodSpec` registry, which maps
method IDs to their adapters and supported options.
"""

__version__ = "0.1.0"

# Lazy import surface: importing TALENT does NOT pull in torch.
# Each name is resolved on first access via `__getattr__`.

_LAZY_API = {
    "Scorer": "TALENT.benchmark.scoring",
    "cross_validate": "TALENT.benchmark",
    "CrossValidationResult": "TALENT.benchmark",
    "cross_validate_from_dataset": "TALENT.benchmark",
    "make_folds": "TALENT.benchmark",
    "run": "TALENT.api",
    "run_from_dataset": "TALENT.api",
    "build_args": "TALENT.api",
    "RunResult": "TALENT.api",
}

_LAZY_REGISTRY = {
    "display_name": "TALENT.model.method_names",
    "MethodSpec": "TALENT.model.method_registry",
    "METHOD_REGISTRY": "TALENT.model.method_registry",
    "Architecture": "TALENT.model.method_registry",
    "Hardware": "TALENT.model.method_registry",
    "OutputType": "TALENT.model.method_registry",
    "get_method_spec": "TALENT.model.method_registry",
    "get_method_class": "TALENT.model.method_registry",
    "list_methods": "TALENT.model.method_registry",
    "deep_method_names": "TALENT.model.method_registry",
    "classical_method_names": "TALENT.model.method_registry",
    "all_method_names": "TALENT.model.method_registry",
}


def __getattr__(name):
    """Lazy attribute resolution. Loads the right submodule on first access."""
    import importlib
    target = _LAZY_REGISTRY.get(name) or _LAZY_API.get(name)
    if target is None:
        raise AttributeError(f"module 'TALENT' has no attribute {name!r}")
    mod = importlib.import_module(target)
    obj = getattr(mod, name)
    globals()[name] = obj  # cache so subsequent attribute access is fast
    return obj


__all__ = ["__version__"] + sorted(set(_LAZY_REGISTRY) | set(_LAZY_API))


def __dir__():
    return sorted(set(globals()).union(__all__))

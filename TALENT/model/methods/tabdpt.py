"""TabDPT method.

TabDPT (`Layer 6 AI <https://github.com/layer6ai-labs/TabDPT-inference>`_)
is a tabular foundation model that combines in-context learning with
retrieval and self-supervised pre-training on real data. Its retrieval step
selects a context from the supplied training set for each query.

The wrapper uses the upstream ``tabdpt`` package (sklearn-compatible
API: ``TabDPTClassifier`` / ``TabDPTRegressor``; weights are downloaded
automatically from the Hugging Face Hub) and exposes the runtime parameters
(``n_estimators`` -- TabDPT's ``n_ensembles`` --, ``context_size``,
``temperature``, ...) and the constructor options (``context_reduction``,
``normalizer``, ...) through ``config['general']`` so they can be tuned without
code changes. Each option is only forwarded to the upstream call that accepts
it, which keeps the wrapper working across the ``tabdpt`` 1.1 -> 1.2+ API
change.

Setup:
    pip install -U tabdpt
"""

import inspect
from importlib.metadata import PackageNotFoundError, version
import os

from TALENT.benchmark.measurement import timed_call
from TALENT.model.methods.foundation_base import SklearnFoundationMethod, resolve_n_estimators


class TabDPTMethod(SklearnFoundationMethod):
    """TabDPT (tabular foundation model with retrieval + ICL)."""

    EAGER_CHECKPOINT_LOAD = False
    DEFAULT_CONTEXT_SIZE = 2048
    DEFAULT_REGRESSION_ENSEMBLES = 2
    DEFAULT_INIT_OPTIONS = {}

    def construct_model(self, model_config=None, cat_indices=None):
        try:
            from tabdpt import TabDPTClassifier, TabDPTRegressor
        except ImportError as e:
            raise ImportError(
                "TabDPT requires the `tabdpt` package. "
                "Install it via: pip install -U tabdpt"
            ) from e

        # TabDPT's constructors take few arguments at __init__ time --
        # most runtime knobs (n_ensembles, context_size, temperature, ...)
        # are passed to predict(). Persist them on self for later.
        general = self.args.config.get('general', {}) or {}
        self._predict_kwargs = {
            "n_ensembles": resolve_n_estimators(
                self.args, self.DEFAULT_REGRESSION_ENSEMBLES if self.is_regression else 8, "n_ensembles"
            ),
            "context_size": general.get("context_size", self.DEFAULT_CONTEXT_SIZE),
            "seed": general.get("seed", self.args.seed),
        }
        if not self.is_regression:
            # Classification-only knobs
            self._predict_kwargs.setdefault("temperature", general.get("temperature", 0.8))
            self._predict_kwargs.setdefault(
                "permute_classes", general.get("permute_classes", True)
            )

        # Constructor options (tabdpt>=1.2). `context_reduction="retrieval"`
        # keeps the kNN-retrieved context of tabdpt<=1.1, whose default it was.
        init_kwargs = {"device": str(self.args.device), **self.DEFAULT_INIT_OPTIONS}
        for k in ("context_reduction", "normalizer", "missing_indicators", "clip_sigma",
                  "feature_reduction", "faiss_metric", "use_flash", "compile", "verbose"):
            if k in general:
                init_kwargs[k] = general[k]

        model_cls = TabDPTRegressor if self.is_regression else TabDPTClassifier
        checkpoint = general.get("model_weight_path", general.get("model_path"))
        if ("model_weight_path" in general and "model_path" in general
                and general["model_path"] != checkpoint):
            raise ValueError("Specify one TabDPT checkpoint using model_path or model_weight_path.")
        if checkpoint is not None:
            init_kwargs["model_weight_path"] = checkpoint
        supported = self._supported_kwargs(model_cls.__init__, init_kwargs)
        if checkpoint is not None and "model_weight_path" not in supported:
            raise ValueError("This tabdpt backend cannot select a local checkpoint. Install tabdpt 1.3.x.")
        if self.EAGER_CHECKPOINT_LOAD:
            self.model = timed_call("load_seconds", model_cls, **supported)
        else:
            self.model = model_cls(**supported)
        self.resolved_checkpoint = os.fspath(checkpoint) if checkpoint is not None else None

    @staticmethod
    def _supported_kwargs(fn, kwargs):
        """Keep only the kwargs that ``fn`` accepts.

        The upstream API changed between releases (e.g. ``n_ensembles`` moved
        from ``predict_proba`` to ``ensemble_predict_proba`` in tabdpt 1.2), so
        options are filtered per call instead of being dropped wholesale when
        one of them is unknown.
        """
        params = inspect.signature(fn).parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return dict(kwargs)
        return {k: v for k, v in kwargs.items() if k in params}

    def _predict_raw(self, X):
        """Call the upstream predictor with the runtime knobs cached at
        construct time, forwarding each knob only if that call accepts it.

        Classification uses ``ensemble_predict_proba`` (tabdpt>=1.2), where
        ``n_ensembles`` / ``permute_classes`` live; older releases accepted
        them in ``predict_proba`` itself.
        """
        if self.is_regression:
            fn = self.model.predict
        else:
            fn = getattr(self.model, "ensemble_predict_proba", None) or self.model.predict_proba
        return fn(X, **self._supported_kwargs(fn, self._predict_kwargs))


class _VersionedTabDPTMethod(TabDPTMethod):
    """Use the architecture and matching publisher checkpoint of one tabdpt release series."""

    EAGER_CHECKPOINT_LOAD = True
    METHOD_NAME = None
    BACKEND_SERIES = None
    CHECKPOINT = None

    def construct_model(self, model_config=None, cat_indices=None):
        try:
            backend_version = version("tabdpt")
        except PackageNotFoundError:
            backend_version = "uninstalled"
        if ".".join(backend_version.split(".")[:2]) != self.BACKEND_SERIES:
            requirement = f"tabdpt=={self.BACKEND_SERIES}.*"
            raise ImportError(
                f"{self.METHOD_NAME} requires {requirement} (found {backend_version}). "
                f"Install it with: pip install '{requirement}'"
            )
        super().construct_model(model_config, cat_indices)
        if self.resolved_checkpoint is None:
            self.resolved_checkpoint = f"Layer6/TabDPT/{self.CHECKPOINT}"


class TabDPTTurboMethod(_VersionedTabDPTMethod):
    """TabDPT-Turbo, the 1.2 release that shares one subsampled context across queries."""

    METHOD_NAME = "tabdpt_turbo"
    BACKEND_SERIES = "1.2"
    CHECKPOINT = "tabdpt1_2.safetensors"
    DEFAULT_CONTEXT_SIZE = None
    DEFAULT_REGRESSION_ENSEMBLES = 8
    DEFAULT_INIT_OPTIONS = {"context_reduction": "subsample", "compile": False}


class TabDPTv13Method(_VersionedTabDPTMethod):
    """TabDPT 1.3."""

    METHOD_NAME = "tabdpt_v1_3"
    BACKEND_SERIES = "1.3"
    CHECKPOINT = "tabdpt1_3.safetensors"

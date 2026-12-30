from TALENT.model.methods.foundation_base import SklearnFoundationMethod
from TALENT.model.lib.query_batches import predict_in_batches, query_batch_size


class TabPFNv3Method(SklearnFoundationMethod):
    """TabPFN v3 method.

    Uses the official `tabpfn>=8.0.0` package. The model version is pinned via
    ``ModelVersion.V3`` because the package's *default* model moves forward
    (``tabpfn`` 9.0 switched it from TabPFN-3 to TabPFN-3.5), so an unpinned
    constructor would silently run a different model.

    Setup:
        pip install -U tabpfn>=8.0.0
    """

    # ``tabpfn.constants.ModelVersion`` member to pin, and how to describe it.
    MODEL_VERSION = "V3"
    MODEL_NAME = "TabPFN v3"
    PACKAGE_REQUIREMENT = "tabpfn>=8.0.0"
    # TabPFN-3 is the package default in tabpfn 8.x, so if the version cannot
    # be pinned (older 8.x without ``create_default_for_version``) the default
    # constructor still loads the right model.
    ALLOW_UNPINNED_FALLBACK = True
    DEFAULT_CLASSIFICATION_ESTIMATORS = 4

    def _predict_raw(self, X):
        size = query_batch_size(self.args.config.get("general") or {})
        predict = super()._predict_raw
        return predict_in_batches(lambda start, stop: predict(X[start:stop]), len(X), size)

    def _build_kwargs(self, cat_indices):
        general = self.args.config.get('general', {}) or {}
        kwargs = dict(
            device=self.args.device,
            random_state=self.args.seed,
            ignore_pretraining_limits=general.get('ignore_pretraining_limits', True),
            categorical_features_indices=cat_indices,
        )
        # Optional knobs forwarded if present in config — keeps the wrapper tolerant
        # to minor signature changes between tabpfn releases.
        for k in ('n_estimators', 'softmax_temperature', 'memory_saving_mode',
                  'fit_mode', 'inference_precision', 'model_path'):
            if k in general:
                kwargs[k] = general[k]
        return kwargs

    def construct_model(self, model_config=None, cat_indices=None):
        cat_indices = cat_indices or []
        try:
            from tabpfn import TabPFNClassifier, TabPFNRegressor
        except ImportError as e:
            raise ImportError(
                f"{self.MODEL_NAME} requires the `{self.PACKAGE_REQUIREMENT}` package. "
                f"Install it via: pip install -U '{self.PACKAGE_REQUIREMENT}'."
            ) from e

        # Default ensemble sizes mirror upstream defaults; users can override via config['general'].
        general = self.args.config.get('general', {}) or {}
        n_est_default = 8 if self.is_regression else self.DEFAULT_CLASSIFICATION_ESTIMATORS
        kwargs = self._build_kwargs(cat_indices)
        # A local checkpoint override can select different weights from the release default.
        self.resolved_checkpoint = kwargs.get('model_path') if isinstance(kwargs.get('model_path'), str) else None
        self.resolved_model_version = self.MODEL_VERSION if kwargs.get('model_path') is None else None
        kwargs.setdefault('n_estimators', general.get('n_estimators', n_est_default))

        model_cls = TabPFNRegressor if self.is_regression else TabPFNClassifier
        try:
            from tabpfn.constants import ModelVersion
            version = getattr(ModelVersion, self.MODEL_VERSION, None)
        except ImportError:
            version = None
        if version is not None and hasattr(model_cls, 'create_default_for_version'):
            # kwargs are applied as overrides, so a configured `model_path`
            # or `n_estimators` still takes precedence.
            self.model = model_cls.create_default_for_version(version, **kwargs)
            return

        if self.ALLOW_UNPINNED_FALLBACK:
            from TALENT.model.method_registry import get_method_spec
            installed = get_method_spec("tabpfn_v3").backend_version()
            if installed and installed.split(".", 1)[0] == "8":
                self.model = model_cls(**kwargs)
                return
        raise ImportError(
            f"The installed `tabpfn` package cannot select {self.MODEL_NAME} "
            f"(ModelVersion.{self.MODEL_VERSION}). "
            f"Install it via: pip install -U '{self.PACKAGE_REQUIREMENT}'."
        )

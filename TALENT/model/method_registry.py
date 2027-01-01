"""Unified method registry for TALENT.

The Python runner and CLI launchers use these specifications to select
adapters, validate options and interpret predictions.

Schema:
    name            : str  -- canonical model_type string used by the CLI
    module          : str  -- importable module path (lazy-loaded on use)
    class_name      : str  -- class name inside that module
    architecture    : Architecture.DEEP | Architecture.CLASSICAL
    hardware        : Hardware.GPU | Hardware.CPU
    output_type     : OutputType.LOGITS | PROBABILITIES | CLASS_LABELS
    cat_policy      : tuple[str, ...] of allowed cat_policy values, or
                      None for "no constraint" (default standard)
    normalization   : str | None -- forced normalization or None
    num_policy      : str | None -- forced num_policy or None
    supports_hpo    : bool
    supports_regression / supports_classification : bool
    train_row_limit : int | None -- default training rows supplied to the adapter.
                      A foundation method's general.sample_size overrides it.
    weights         : str | None -- where a pre-trained model's weights come
                      from and how they are obtained (foundation models);
                      also shown when loading the weights fails.
    max_classes     : int | None -- documented classification limit, if known
    notes           : str
    backend_distribution : str | None -- optional package name for version lookup
"""

from __future__ import annotations

import importlib
from importlib import metadata
import importlib.resources as _pkg_resources
import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


# ----------------------------------------------------------------------------
#  Bundled-resource resolution
# ----------------------------------------------------------------------------

def resolve_bundled_path(relative: str) -> Optional[str]:
    """Resolve a path relative to the installed ``TALENT`` package.

    Returns the absolute filesystem path if the resource exists, or
    ``None`` otherwise. Use this for bundled checkpoints and configs so
    that the package keeps working regardless of the user's current
    working directory (the historical hardcoded ``"./TALENT/..."`` paths
    only worked when run from the repository root).

    Example::

        path = resolve_bundled_path("model/models/models_tabpfn/tabpfn-v2-classifier.ckpt")
        # -> "/site-packages/TALENT/model/models/models_tabpfn/tabpfn-v2-classifier.ckpt"
        #    or None if not bundled (auto-download fallback)
    """
    try:
        import TALENT
        p = _pkg_resources.files(TALENT).joinpath(relative)
        # `Traversable` may be a filesystem path or a zipfile entry; convert
        # to str and check existence on the filesystem (not in a zip).
        path_str = str(p)
        if os.path.exists(path_str):
            return path_str
    except Exception:
        pass
    return None


def offline_weights_only() -> bool:
    """Respect offline mode even when the Hub was imported before it was set."""
    return any(
        os.environ.get(key, "").strip().lower() in {"1", "on", "yes", "true"}
        for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    )


def download_from_hf_hub(
    repo_id: str, filename: Optional[str] = None, *, revision: Optional[str] = None
) -> str:
    """Download a checkpoint from the Hugging Face Hub and return its local path.

    Fallback for checkpoints that are not bundled with the package. With
    ``filename`` a single file is fetched; without it the whole repository
    snapshot is fetched and its directory is returned. Pass ``revision`` to
    select a release or commit. Downloads are cached by ``huggingface_hub``.
    """
    try:
        from huggingface_hub import hf_hub_download, snapshot_download
    except ImportError as e:
        raise ImportError(
            f"The checkpoint from {repo_id!r} is not bundled with TALENT and "
            "`huggingface_hub` is not installed to download it. Install it via "
            "`pip install huggingface_hub`, or place the checkpoint manually."
        ) from e
    offline = offline_weights_only()
    if filename is not None:
        if offline:
            # Even local_files_only downloads can build HTTP headers and fetch
            # Hub client metadata if offline mode changed after import.
            from huggingface_hub import try_to_load_from_cache
            cached = try_to_load_from_cache(repo_id=repo_id, filename=filename, revision=revision)
            if not isinstance(cached, (str, os.PathLike)):
                raise FileNotFoundError("Checkpoint unavailable in the offline Hub cache")
            return os.fspath(cached)
        return hf_hub_download(repo_id=repo_id, filename=filename, revision=revision)
    options = {"local_files_only": True, "token": False} if offline else {}
    return snapshot_download(repo_id=repo_id, revision=revision, **options)


def talent_cache_dir() -> str:
    """Directory for weights that are not managed by the Hugging Face cache.

    ``$TALENT_CACHE_DIR`` if set, otherwise ``~/.cache/talent``.
    """
    return os.environ.get("TALENT_CACHE_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "talent"
    )


# Exception class names (or name fragments) that indicate the pretrained
# weights could not be downloaded / authorised / found.
_WEIGHTS_ERROR_NAMES = (
    "GatedRepo", "RepositoryNotFound", "RevisionNotFound", "EntryNotFound",
    "LocalEntryNotFound", "HfHubHTTPError", "OfflineModeIsEnabled", "HTTPError",
    "ConnectTimeout", "ReadTimeout", "SSLError", "License", "Token", "Auth",
)
_WEIGHTS_ERROR_MODULES = ("huggingface_hub", "requests", "urllib3", "urllib.error")


def _is_weights_error(exc: BaseException) -> bool:
    if isinstance(exc, (FileNotFoundError, PermissionError, ConnectionError, TimeoutError)):
        return True
    for cls in type(exc).__mro__:
        module = getattr(cls, "__module__", "") or ""
        if module.startswith(_WEIGHTS_ERROR_MODULES):
            return True
        if any(fragment in cls.__name__ for fragment in _WEIGHTS_ERROR_NAMES):
            return True
    return False


class weights_download_hint:
    """Context manager that explains how to obtain a model's pretrained weights.

    Wrap the code that loads or downloads a foundation model's checkpoint.
    Download / authentication / missing-file errors are re-raised as a
    ``RuntimeError`` naming the weight source declared in the method registry
    (``MethodSpec.weights``) and the usual fixes; all other errors propagate
    unchanged.
    """

    def __init__(self, model_type: str):
        self.model_type = model_type

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc is None or not isinstance(exc, Exception) or not _is_weights_error(exc):
            return False
        spec = METHOD_REGISTRY.get(self.model_type)
        source = spec.weights if spec is not None and spec.weights else "see the method's documentation"
        # Provider messages and chained tracebacks may include signed URLs.
        raise RuntimeError(
            f"Could not load the pretrained weights for {self.model_type!r} "
            f"({type(exc).__name__}).\n"
            f"Weights: {source}\n"
            "Check the checkpoint path and model license. For gated Hugging Face "
            "repositories, use an authorized Hub login or process-scoped HF_TOKEN. "
            "For offline runs, stage the required weights first and select the "
            "model cache (HF_HUB_CACHE, TABPFN_MODEL_CACHE_DIR or TALENT_CACHE_DIR)."
        ) from None


# ----------------------------------------------------------------------------
#  Enums
# ----------------------------------------------------------------------------

class Architecture(str, Enum):
    DEEP = "deep"
    CLASSICAL = "classical"


class Hardware(str, Enum):
    GPU = "gpu"
    CPU = "cpu"


class OutputType(str, Enum):
    """What `predict()` returns for classification tasks.

    Output types:
      - LOGITS:        raw network output, needs softmax/sigmoid externally
      - PROBABILITIES: already in [0,1] summing to 1 (e.g. predict_proba)
      - CLASS_LABELS:  hard predictions (regression-only methods, or models
                       without probabilistic outputs)
    """
    LOGITS = "logits"
    PROBABILITIES = "probabilities"
    CLASS_LABELS = "class_labels"


# Sentinel: the special cat_policy '!indices' in asserts means "anything
# except indices". We encode this as the tuple of all *other* valid policies.
_ALL_CAT_POLICIES = ("ordinal", "ohe", "binary", "hash", "loo", "target",
                     "catboost", "tabr_ohe")  # everything except 'indices'


# ----------------------------------------------------------------------------
#  MethodSpec dataclass
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class MethodSpec:
    name: str
    module: str
    class_name: str
    architecture: Architecture
    hardware: Hardware
    output_type: OutputType
    cat_policy: Optional[Tuple[str, ...]] = None
    normalization: Optional[str] = None
    num_policy: Optional[str] = None
    supports_hpo: bool = True
    supports_regression: bool = True
    supports_classification: bool = True
    train_row_limit: Optional[int] = None
    weights: Optional[str] = None
    notes: str = ""
    backend_distribution: Optional[str] = None
    max_features: Optional[int] = None
    fit_role: str = "model_fit"
    max_classes: Optional[int] = None

    def backend_version(self) -> Optional[str]:
        """Installed optional backend version, if declared and discoverable."""
        if self.backend_distribution is None:
            return None
        try:
            return metadata.version(self.backend_distribution)
        except metadata.PackageNotFoundError:
            return None

    def preflight(self, checkpoint_path=None) -> Dict[str, Any]:
        """Inspect local metadata without loading an estimator or downloading weights."""
        return {
            "method": self.name,
            "supports_classification": self.supports_classification,
            "supports_regression": self.supports_regression,
            "supports_hpo": self.supports_hpo,
            "recommended_hardware": self.hardware.value,
            "train_row_limit": self.train_row_limit,
            "max_features": self.max_features,
            "fit_role": self.fit_role,
            "backend_distribution": self.backend_distribution,
            "backend_version": self.backend_version(),
            "weights": self.weights,
            "checkpoint_exists": None if checkpoint_path is None else os.path.exists(checkpoint_path),
        }

    def get_class(self):
        """Lazy-import the method class from its module."""
        mod = importlib.import_module(self.module)
        return getattr(mod, self.class_name)

    def validate_args(self, args) -> None:
        """Raise ValueError if `args` violates this spec's preprocessing
        constraints. Used by the high-level runner to fail fast with a
        readable message instead of an obscure `assert`.
        """
        problems: List[str] = []
        if self.cat_policy is not None and getattr(args, 'cat_policy', None) not in self.cat_policy:
            problems.append(
                f"cat_policy must be one of {self.cat_policy}, got "
                f"{getattr(args, 'cat_policy', None)!r}"
            )
        if self.normalization is not None and getattr(args, 'normalization', None) != self.normalization:
            problems.append(
                f"normalization must be {self.normalization!r}, got "
                f"{getattr(args, 'normalization', None)!r}"
            )
        if self.num_policy is not None and getattr(args, 'num_policy', None) != self.num_policy:
            problems.append(
                f"num_policy must be {self.num_policy!r}, got "
                f"{getattr(args, 'num_policy', None)!r}"
            )
        if not self.supports_hpo and getattr(args, 'tune', False):
            problems.append(f"{self.name} does not support HPO (set tune=False)")
        if problems:
            raise ValueError(
                f"Invalid args for method {self.name!r}:\n  - " + "\n  - ".join(problems)
            )


# ----------------------------------------------------------------------------
#  Registry data
# ----------------------------------------------------------------------------

def _spec(name, module, class_name, architecture, hardware, output_type, **kw):
    return MethodSpec(
        name=name, module=module, class_name=class_name,
        architecture=architecture, hardware=hardware, output_type=output_type,
        **kw,
    )


# Convenience shortcuts to keep entries readable
_DEEP = Architecture.DEEP
_CLASSICAL = Architecture.CLASSICAL
_GPU = Hardware.GPU
_CPU = Hardware.CPU
_LOGITS = OutputType.LOGITS
_PROBS = OutputType.PROBABILITIES
_LABELS = OutputType.CLASS_LABELS


# Weight source shared by the `tabpfn`-package models (v2.5 / v2.6 / v3 / v3.5).
_TABPFN_WEIGHTS = (
    "Downloaded automatically by the `tabpfn` package (Hugging Face Prior-Labs/...). "
    "The model license must be accepted once; for headless runs accept it on the "
    "Prior Labs platform and use a process-scoped TABPFN_TOKEN with TABPFN_NO_BROWSER=1. See "
    "https://docs.priorlabs.ai/models/accessing-model-weights."
)


_METHODS_DEEP = [
    # ----- Basic neural -----
    _spec("mlp", "TALENT.model.methods.mlp", "MLPMethod",
          _DEEP, _GPU, _LOGITS, cat_policy=_ALL_CAT_POLICIES),
    _spec("resnet", "TALENT.model.methods.resnet", "ResNetMethod",
          _DEEP, _GPU, _LOGITS, cat_policy=_ALL_CAT_POLICIES),
    _spec("snn", "TALENT.model.methods.snn", "SNNMethod",
          _DEEP, _GPU, _LOGITS, cat_policy=("indices",)),
    _spec("realmlp", "TALENT.model.methods.realmlp", "RealMLPMethod",
          _DEEP, _GPU, _PROBS, cat_policy=("indices",),
          notes="Classifier predict() returns predict_proba output."),
    _spec("mlp_plr", "TALENT.model.methods.mlp_plr", "MLP_PLRMethod",
          _DEEP, _GPU, _LOGITS, cat_policy=("tabr_ohe",), num_policy=None),

    # ----- Transformer-based -----
    _spec("autoint", "TALENT.model.methods.autoint", "AutoIntMethod",
          _DEEP, _GPU, _LOGITS, cat_policy=("indices",)),
    _spec("saint", "TALENT.model.methods.saint", "SaintMethod",
          _DEEP, _GPU, _LOGITS, cat_policy=("indices",)),
    _spec("ftt", "TALENT.model.methods.ftt", "FTTMethod",
          _DEEP, _GPU, _LOGITS, cat_policy=("indices",)),
    _spec("tabtransformer", "TALENT.model.methods.tabtransformer", "TabTransformerMethod",
          _DEEP, _GPU, _LOGITS, cat_policy=("indices",)),
    _spec("excelformer", "TALENT.model.methods.excelformer", "ExcelFormerMethod",
          _DEEP, _GPU, _LOGITS, cat_policy=_ALL_CAT_POLICIES),
    _spec("t2gformer", "TALENT.model.methods.t2gformer", "T2GFormerMethod",
          _DEEP, _GPU, _LOGITS, cat_policy=("indices",)),
    _spec("amformer", "TALENT.model.methods.amformer", "AMFormerMethod",
          _DEEP, _GPU, _LOGITS, cat_policy=("indices",)),
    _spec("trompt", "TALENT.model.methods.trompt", "TromptMethod",
          _DEEP, _GPU, _LOGITS, cat_policy=("indices",)),

    # ----- Tree-mimic / specialized -----
    _spec("dcn2", "TALENT.model.methods.dcn2", "DCN2Method",
          _DEEP, _GPU, _LOGITS, cat_policy=("indices",)),
    _spec("node", "TALENT.model.methods.node", "NodeMethod",
          _DEEP, _GPU, _LOGITS, cat_policy=_ALL_CAT_POLICIES),
    _spec("tabcaps", "TALENT.model.methods.tabcaps", "TabCapsMethod",
          _DEEP, _GPU, _PROBS, cat_policy=_ALL_CAT_POLICIES,
          supports_regression=False),
    _spec("tabnet", "TALENT.model.methods.tabnet", "TabNetMethod",
          _DEEP, _GPU, _PROBS, cat_policy=_ALL_CAT_POLICIES,
          notes="Classifier predict() returns predict_proba output."),
    _spec("danets", "TALENT.model.methods.danets", "DANetsMethod",
          _DEEP, _GPU, _LOGITS, cat_policy=_ALL_CAT_POLICIES),
    _spec("grownet", "TALENT.model.methods.grownet", "GrowNetMethod",
          _DEEP, _GPU, _LOGITS, cat_policy=("indices",)),
    _spec("grande", "TALENT.model.methods.grande", "GRANDEMethod",
          _DEEP, _GPU, _LOGITS, cat_policy=("indices",)),
    _spec("tabm", "TALENT.model.methods.tabm", "TabMMethod",
          _DEEP, _GPU, _LOGITS, cat_policy=("indices",)),
    _spec("tabpack", "TALENT.model.methods.tabpack", "TabPackMethod",
          _DEEP, _GPU, _PROBS, cat_policy=("indices",),
          normalization="none", num_policy="none", supports_hpo=False,
          backend_distribution="tabpackage",
          notes="Trains 64 MLPs with sampled hyperparameters in parallel and ensembles them on the "
                "validation partition. Estimator options go in config['model']."),

    # ----- KNN-style -----
    _spec("tabr", "TALENT.model.methods.tabr", "TabRMethod",
          _DEEP, _GPU, _LOGITS, cat_policy=("tabr_ohe",), num_policy="none"),
    _spec("modernNCA", "TALENT.model.methods.modernNCA", "ModernNCAMethod",
          _DEEP, _GPU, _LOGITS, cat_policy=("tabr_ohe",), num_policy="none"),
    _spec("dnnr", "TALENT.model.methods.dnnr", "DNNRMethod",
          _DEEP, _GPU, _LABELS, cat_policy=_ALL_CAT_POLICIES,
          supports_classification=False,
          notes="Regression-only KNN-based method."),

    # ----- Regularization-based -----
    _spec("tangos", "TALENT.model.methods.tangos", "TangosMethod",
          _DEEP, _GPU, _LOGITS, cat_policy=_ALL_CAT_POLICIES),
    _spec("switchtab", "TALENT.model.methods.switchtab", "SwitchTabMethod",
          _DEEP, _GPU, _LOGITS, cat_policy=_ALL_CAT_POLICIES),
    _spec("ptarl", "TALENT.model.methods.ptarl", "PTARLMethod",
          _DEEP, _GPU, _LOGITS, cat_policy=("indices",)),
    _spec("trc", "TALENT.model.methods.trc", "TRCMethod",
          _DEEP, _GPU, _LOGITS, cat_policy=("indices",),
          notes="Deep Tabular Representation Corrector with a frozen "
                "FT-Transformer backbone and two-stage training."),
    _spec("bishop", "TALENT.model.methods.bishop", "BiSHopMethod",
          _DEEP, _GPU, _LOGITS, cat_policy=("indices",)),
    _spec("protogate", "TALENT.model.methods.protogate", "ProtoGateMethod",
          _DEEP, _GPU, _PROBS, cat_policy=_ALL_CAT_POLICIES,
          supports_regression=False,
          notes="ProtoGate predict() returns neighbor-vote probabilities."),
    _spec("tabautopnpnet", "TALENT.model.methods.tabautopnpnet", "TabAutoPNPNetMethod",
          _DEEP, _GPU, _LOGITS, cat_policy=("tabr_ohe",)),

    # ----- Foundation models -----
    # `weights` documents where each model's pre-trained weights come from; it
    # is also shown when loading them fails (see `weights_download_hint`).
    _spec("tabpfn", "TALENT.model.methods.tabpfn", "TabPFNMethod",
          _DEEP, _GPU, _PROBS, fit_role="context_setup", cat_policy=("indices",),
          normalization="none", num_policy="none",
          supports_hpo=False, supports_regression=False,
          train_row_limit=1_000, max_features=100,
          weights="Bundled with TALENT (TALENT/model/models/models_tabpfn/).",
          notes="TabPFN v1 (bundled). Up to 1k samples; classification only."),
    _spec("tabpfn_v2", "TALENT.model.methods.tabpfn_v2", "TabPFNMethod",
          _DEEP, _GPU, _PROBS, fit_role="context_setup", cat_policy=("indices",),
          normalization="none", num_policy="none",
          supports_hpo=False, train_row_limit=10_000,
          weights="Downloaded automatically from Hugging Face (Prior-Labs/TabPFN-v2-clf, "
                  "Prior-Labs/TabPFN-v2-reg) unless bundled under TALENT/model/models/models_tabpfn/.",
          notes="TabPFN v2 (bundled, Nature 2025)."),
    _spec("tabpfn_real", "TALENT.model.methods.tabpfn_real", "TabPFNRealMethod",
          _DEEP, _GPU, _PROBS, fit_role="context_setup", cat_policy=("indices",),
          normalization="none", num_policy="none",
          supports_hpo=False, supports_regression=False, train_row_limit=10_000,
          weights="Downloaded automatically from Hugging Face (Prior-Labs/TabPFN-v2-clf, "
                  "tabpfn-v2-classifier-finetuned-zk73skhh.ckpt) unless bundled under "
                  "TALENT/model/models/models_tabpfn/.",
          notes="Real-TabPFN uses the historical TabPFN v2 checkpoint filename; classification only."),
    _spec("tabpfn_v2_5", "TALENT.model.methods.tabpfn_v2_5", "TabPFNv2_5Method",
          _DEEP, _GPU, _PROBS, fit_role="backend_fit", cat_policy=("indices",),
          normalization="none", num_policy="none",
          supports_hpo=False, train_row_limit=100_000,
          backend_distribution="tabpfn",
          weights=_TABPFN_WEIGHTS,
          notes="TabPFN v2.5 (PriorLabs Nov 2025; external `tabpfn>=8.0.0`, pinned via "
                "ModelVersion.V2_5). TALENT keeps the existing 100k training-row budget."),
    _spec("tabpfn_v2_6", "TALENT.model.methods.tabpfn_v2_6", "TabPFNv2_6Method",
          _DEEP, _GPU, _PROBS, fit_role="backend_fit", cat_policy=("indices",),
          normalization="none", num_policy="none",
          supports_hpo=False, train_row_limit=50_000,
          backend_distribution="tabpfn",
          weights=_TABPFN_WEIGHTS,
          notes="TabPFN v2.6 (PriorLabs 2026; external `tabpfn>=8.0.0`, pinned via "
                "ModelVersion.V2_6). The model card recommends at most 50k rows."),
    _spec("tabpfn_v3", "TALENT.model.methods.tabpfn_v3", "TabPFNv3Method",
          _DEEP, _GPU, _PROBS, fit_role="backend_fit", cat_policy=("indices",),
          normalization="none", num_policy="none",
          supports_hpo=False, train_row_limit=1_000_000,
          backend_distribution="tabpfn",
          weights=_TABPFN_WEIGHTS,
          notes="TabPFN v3 (external `tabpfn>=8.0.0`, pinned via ModelVersion.V3). "
                "~1M-row context."),
    _spec("tabpfn_v3_5", "TALENT.model.methods.tabpfn_v3_5", "TabPFNv3_5Method",
          _DEEP, _GPU, _PROBS, fit_role="backend_fit", cat_policy=("indices",),
          normalization="none", num_policy="none",
          supports_hpo=False, train_row_limit=1_000_000,
          backend_distribution="tabpfn",
          weights=_TABPFN_WEIGHTS,
          notes="TabPFN-3.5 (PriorLabs Sep 2026; external `tabpfn>=9.0.0`). "
                "Up to 1M training rows within the device's memory budget; "
                "set general.fast for TabPFN-3.5-Fast."),
    _spec("hyperfast", "TALENT.model.methods.hyperfast", "HyperFastMethod",
          _DEEP, _GPU, _PROBS, fit_role="backend_fit", cat_policy=("indices",),
          normalization="none", num_policy="none",
          supports_hpo=False, supports_regression=False,
          weights="Downloaded automatically from figshare to $TALENT_CACHE_DIR/hyperfast/ "
                  "(default ~/.cache/talent) unless bundled under TALENT/model/models/hyperfast/.",
          notes="HyperFast meta-trained hypernetwork; classification only."),
    _spec("tabptm", "TALENT.model.methods.tabptm", "TabPTMMethod",
          _DEEP, _GPU, _LOGITS, cat_policy=("ohe",),
          normalization="standard", num_policy="none",
          supports_hpo=False,
          weights="Regression checkpoint bundled with TALENT (TALENT/model/models/models_tabptm/); "
                  "the classification checkpoint is not publicly available.",
          notes="TabPTM meta-representation model; only the regression checkpoint is distributed."),
    _spec("tabicl", "TALENT.model.methods.tabicl", "TabICLMethod",
          _DEEP, _GPU, _PROBS, fit_role="context_setup", cat_policy=("indices",),
          normalization="none", num_policy="none",
          supports_hpo=False, supports_regression=False, train_row_limit=500_000,
          weights="Downloaded automatically from Hugging Face (jingang/TabICL-clf) unless "
                  "bundled under TALENT/model/models/models_tabicl/.",
          notes="TabICL v1.1 (bundled); classification only — use tabicl_v2 for regression."),
    _spec("tabicl_v2", "TALENT.model.methods.tabicl_v2", "TabICLv2Method",
          _DEEP, _GPU, _PROBS, fit_role="backend_fit", cat_policy=("indices",),
          normalization="none", num_policy="none",
          supports_hpo=False, train_row_limit=1_000_000,
          backend_distribution="tabicl",
          weights="Downloaded automatically by the `tabicl` package from Hugging Face (jingang/TabICL).",
          notes="TabICL v2 (external `tabicl>=2.0.0`); supports regression."),
    _spec("mitra", "TALENT.model.methods.mitra", "MitraMethod",
          _DEEP, _GPU, _LOGITS, fit_role="context_setup", cat_policy=("indices",),
          normalization="none", num_policy="none",
          supports_hpo=False, train_row_limit=10_000,
          weights="Downloaded automatically from Hugging Face (autogluon/mitra-classifier, "
                  "autogluon/mitra-regressor) unless bundled under TALENT/model/models/models_mitra/.",
          notes="Mitra (Amazon Science). ICL with cross-attention; O(N_train * N_test) memory."),
    _spec("mitra_v2", "TALENT.model.methods.mitra_v2", "MitraV2Method",
          _DEEP, _GPU, _LOGITS, fit_role="context_setup", cat_policy=("indices",),
          normalization="none", num_policy="none",
          supports_hpo=False,
          weights="Downloaded automatically from Hugging Face (autogluon/mitra-classifier-2, "
                  "autogluon/mitra-regressor-2) unless bundled under TALENT/model/models/models_mitra_v2/.",
          notes="Mitra-v2 zero-shot. Selects prediction support from the full training fold."),
    _spec("limix", "TALENT.model.methods.limix", "LimiXMethod",
          _DEEP, _GPU, _PROBS, fit_role="context_setup", cat_policy=("indices",),
          normalization="none", num_policy="none",
          supports_hpo=False,
          weights="Downloaded automatically from Hugging Face (stable-ai/LimiX-16M) unless "
                  "bundled under TALENT/model/models/models_limix/.",
          notes="LimiX-16M (bundled LimiX v1 code); classifier returns probabilities."),
    _spec("limix_v2", "TALENT.model.methods.limix_v2", "LimiXV2Method",
          _DEEP, _GPU, _PROBS, fit_role="context_setup", cat_policy=("indices",),
          normalization="none", num_policy="none",
          supports_hpo=False,
          backend_distribution="ldm-limix",
          weights="Downloaded automatically from Hugging Face (stable-ai/LimiX-2, LimiX-2.ckpt) "
                  "unless bundled under TALENT/model/models/models_limix/.",
          max_classes=10,
          notes="LimiX-2 (StableAI, Sep 2026; external `LimiX` package from GitHub, "
                "Python >= 3.12). Classification with 2-10 classes."),
    _spec("tabdpt", "TALENT.model.methods.tabdpt", "TabDPTMethod",
          _DEEP, _GPU, _PROBS, fit_role="backend_fit", cat_policy=("indices",),
          normalization="none", num_policy="none",
          supports_hpo=False,
          backend_distribution="tabdpt",
          weights="Downloaded automatically by the `tabdpt` package from Hugging Face (Layer6/TabDPT).",
          notes="TabDPT (Layer 6 AI). ICL + retrieval; supports both "
                "classification and regression. External `tabdpt` package."),
    _spec("limix_v2_1016", "TALENT.model.methods.limix_v2", "LimiXV21016Method",
          _DEEP, _GPU, _PROBS, fit_role="context_setup", cat_policy=("indices",),
          normalization="none", num_policy="none", supports_hpo=False,
          backend_distribution="ldm-limix",
          weights="stable-ai/LimiX-2-1016, LimiX-2-1016.ckpt",
          max_classes=10,
          notes="Retrained LimiX-2 checkpoint. Supports 2–10 classes or regression."),
    _spec("tabdpt_turbo", "TALENT.model.methods.tabdpt", "TabDPTTurboMethod",
          _DEEP, _GPU, _PROBS, fit_role="backend_fit", cat_policy=("indices",),
          normalization="none", num_policy="none", supports_hpo=False,
          backend_distribution="tabdpt",
          weights="Layer6/TabDPT, tabdpt1_2.safetensors",
          notes="TabDPT-Turbo. Requires tabdpt==1.2.*. Set general.model_weight_path for a local checkpoint."),
    _spec("tabdpt_v1_3", "TALENT.model.methods.tabdpt", "TabDPTv13Method",
          _DEEP, _GPU, _PROBS, fit_role="backend_fit", cat_policy=("indices",),
          normalization="none", num_policy="none", supports_hpo=False,
          backend_distribution="tabdpt",
          weights="Layer6/TabDPT, tabdpt1_3.safetensors",
          notes="Requires tabdpt==1.3.*. Set general.model_weight_path for a local checkpoint."),
    _spec("inpriora", "TALENT.model.methods.inpriora", "InprioraMethod",
          _DEEP, _GPU, _PROBS, fit_role="backend_fit", cat_policy=("indices",),
          normalization="none", num_policy="none", supports_hpo=False,
          backend_distribution="inpriora",
          weights="ai-for-data/inpriora",
          notes="Local classification and regression with the optional Inpriora inference package."),
    _spec("seldon", "TALENT.model.methods.seldon", "SeldonMethod",
          _DEEP, _GPU, _PROBS, fit_role="backend_fit", cat_policy=("indices",),
          normalization="none", num_policy="none", supports_hpo=False,
          backend_distribution="neuralk-oss",
          weights="Neuralk-AI/seldon (gated)",
          notes="Local Seldon inference with neuralk-oss."),
    _spec("seldon_mini", "TALENT.model.methods.seldon", "SeldonMiniMethod",
          _DEEP, _GPU, _PROBS, fit_role="backend_fit", cat_policy=("indices",),
          normalization="none", num_policy="none", supports_hpo=False,
          backend_distribution="neuralk-oss",
          weights="Neuralk-AI/seldon-mini (gated)",
          notes="Local Seldon-mini inference with neuralk-oss."),
    _spec("lattice", "TALENT.model.methods.lattice", "LatticeMethod",
          _DEEP, _GPU, _PROBS, fit_role="context_setup", cat_policy=("indices",),
          normalization="none", num_policy="none", supports_hpo=False,
          backend_distribution="hachure-lattice",
          weights="hachure-ai/Lattice@v1.0.1 (cls.ckpt or reg.ckpt, CC BY-NC 4.0).",
          notes="Lattice (~38M parameters). Supports CPU and CUDA."),
    _spec("lattice_tiny", "TALENT.model.methods.lattice", "LatticeTinyMethod",
          _DEEP, _GPU, _PROBS, fit_role="context_setup", cat_policy=("indices",),
          normalization="none", num_policy="none", supports_hpo=False,
          backend_distribution="hachure-lattice",
          weights="hachure-ai/Lattice-tiny@v1.0.1 (cls.ckpt or reg.ckpt, CC BY-NC 4.0).",
          notes="Lattice-tiny (~10M parameters). Supports CPU and CUDA."),
    _spec("tababax", "TALENT.model.methods.tababax", "TabAbaxMethod",
          _DEEP, _GPU, _PROBS, fit_role="context_setup", cat_policy=("indices",),
          normalization="none", num_policy="none", supports_hpo=False,
          backend_distribution="tababax",
          weights="Task-specific checkpoints from tababax-ai/TabAbax (CC BY-NC 4.0).",
          notes="Local TabAbax classification and regression via the optional tababax backend."),
    _spec("tabpoint", "TALENT.model.methods.tabpoint", "TabPOINTMethod",
          _DEEP, _GPU, _PROBS, fit_role="context_setup", cat_policy=("indices",),
          normalization="none", num_policy="none", supports_hpo=False,
          backend_distribution="tabpoint",
          weights="kingofabs/tabpoint (gated, CC BY-NC 4.0). Accept the conditions on the model page and log in.",
          notes="TabPOINT (21.7M parameters). One checkpoint for classification and regression. "
                "Requires PyTorch >= 2.10."),
    _spec("lightpfn", "TALENT.model.methods.lightpfn", "LightPFNMethod",
          _DEEP, _GPU, _PROBS, fit_role="context_setup", cat_policy=("indices",),
          normalization="none", num_policy="none", supports_hpo=False,
          backend_distribution="lightpfn",
          weights="Task-specific checkpoints from ueuegio/LightPFN (Apache 2.0).",
          notes="LightPFN 2 (27.5M parameters for classification, 27.7M for regression)."),
    _spec("tabsil", "TALENT.model.methods.tabsil", "TabSilMethod",
          _DEEP, _GPU, _PROBS, fit_role="context_setup", cat_policy=("indices",),
          normalization="none", num_policy="none", supports_hpo=False,
          backend_distribution="tabsil",
          weights="aiden-jeon/tabsil-1-5 (Apache 2.0).",
          max_classes=160,
          notes="TabSil 1.5. One checkpoint for classification (up to 160 classes) and regression."),
    _spec("tabh2o", "TALENT.model.methods.tabh2o", "TabH2OMethod",
          _DEEP, _GPU, _PROBS, fit_role="context_setup", cat_policy=("indices",),
          normalization="none", num_policy="none", supports_hpo=False,
          backend_distribution="h2ofm",
          weights="h2oai/tabh2o-v1.1 (H2O Non-Commercial License).",
          notes="TabH2O 1.1. One checkpoint for classification and regression."),
    _spec("refineicl_v2", "TALENT.model.methods.refineicl_v2", "RefineICLv2Method",
          _DEEP, _GPU, _PROBS, fit_role="context_setup", cat_policy=("indices",),
          normalization="none", num_policy="none", supports_hpo=False,
          backend_distribution="refineicl",
          weights="Task-specific checkpoints from inclusionAI/LingSante-Pulse-RefineICL-2 (MITNC 1.0, non-commercial).",
          notes="RefineICL-2 without the optional thinking stage. Set general.thinking=True to enable it. "
                "Requires Python >= 3.11."),
    _spec("firepfn", "TALENT.model.methods.firepfn", "FirePFNMethod",
          _DEEP, _GPU, _PROBS, fit_role="context_setup", cat_policy=("indices",),
          normalization="none", num_policy="none", supports_hpo=False,
          supports_regression=False,
          backend_distribution="FirePFN",
          weights="LUHAI/FirePFN, fire-pfn.ckpt (BSD 3-Clause, encoder under OpenMDW 1.1).",
          notes="FirePFN; classification only. Requires Python >= 3.12 and a CUDA GPU."),
    _spec("ftfm", "TALENT.model.methods.ftfm", "FTFMMethod",
          _DEEP, _GPU, _PROBS, fit_role="context_setup", cat_policy=("indices",),
          normalization="none", num_policy="none", supports_hpo=False,
          supports_regression=False,
          backend_distribution="ftfm",
          weights="josifgrabocka/ftfm (CC BY-NC 4.0).",
          notes="FTFM; classification only. More than 10 classes use error-correcting output codes."),
    _spec("tabswift", "TALENT.model.methods.tabswift", "TabSwiftMethod",
          _DEEP, _GPU, _PROBS, fit_role="context_setup", cat_policy=("indices",),
          normalization="none", num_policy="none", supports_hpo=False,
          train_row_limit=10_000,
          weights="Downloaded automatically from Hugging Face (LAMDA-Tabular/TabSwift, swift.ckpt) unless "
                  "bundled under TALENT/model/models/models_tabswift/.",
          notes="TabSwift (ICML 2026, bundled code). One checkpoint for classification and regression."),
    _spec("iltm", "TALENT.model.methods.iltm", "iLTMMethod",
          _DEEP, _GPU, _PROBS, fit_role="model_fit", cat_policy=("indices",),
          normalization="none", num_policy="none",
          backend_distribution="iltm",
          weights="Downloaded automatically by the `iltm` package from Hugging Face (dbonet/iLTM, Apache 2.0).",
          max_classes=100,
          notes="iLTM. Pretrained hypernetwork with tree embeddings and retrieval, fine-tuned per dataset. "
                "Up to 100 classes. Estimator options go in config['model']."),
    _spec("tabfm", "TALENT.model.methods.tabfm", "TabFMMethod",
          _DEEP, _GPU, _PROBS, fit_role="backend_fit", cat_policy=("indices",),
          normalization="none", num_policy="none",
          supports_hpo=False,
          backend_distribution="tabfm",
          weights="Downloaded automatically by the `tabfm` package from Hugging Face "
                  "(google/tabfm-1.0.0-pytorch).",
          max_classes=10,
          notes="TabFM v1.0.0 (Google Research). Zero-shot ICL foundation "
                "model via optional `tabfm[pytorch]`; classification is "
                "limited to 10 classes by the upstream model."),
    _spec("kumo_tabular", "TALENT.model.methods.kumo_tabular", "KumoTabularMethod",
          _DEEP, _GPU, _PROBS, fit_role="backend_fit", cat_policy=("indices",),
          normalization="none", num_policy="none",
          supports_hpo=False,
          backend_distribution="structured-data-models",
          weights="Downloaded automatically by `structured-data-models` from Hugging Face "
                  "(nvidia/Kumo-Tabular).",
          notes="NVIDIA Kumo Tabular (Sep 2026; external `structured-data-models`, "
                "Python >= 3.11). Sizes small/medium/large via general.size."),
    _spec("causilo", "TALENT.model.methods.causilo", "CausiloMethod",
          _DEEP, _GPU, _PROBS, fit_role="backend_fit", cat_policy=("indices",),
          normalization="none", num_policy="none",
          supports_hpo=False,
          backend_distribution="causilo",
          weights="The installed causilo package selects its default checkpoint unless a local path is supplied.",
          notes="Causilo (Nums AI, Sep 2026; external `causilo`, PyTorch >= 2.13)."),
    _spec("causilo_v1_0", "TALENT.model.methods.causilo", "Causilo10Method",
          _DEEP, _GPU, _PROBS, fit_role="context_setup", cat_policy=("indices",),
          normalization="none", num_policy="none", supports_hpo=False,
          backend_distribution="causilo",
          weights="Task-specific classifier and regressor checkpoints from nums-ai/causilo.",
          notes="Explicit Causilo 1.0 architecture through the version selector in causilo>=1.5.0."),
    _spec("causilo_v1_5", "TALENT.model.methods.causilo", "Causilo15Method",
          _DEEP, _GPU, _PROBS, fit_role="context_setup", cat_policy=("indices",),
          normalization="none", num_policy="none", supports_hpo=False,
          backend_distribution="causilo",
          weights="Task-specific classifier and regressor checkpoints from nums-ai/causilo-1.5.",
          notes="Explicit Causilo 1.5 architecture. Requires causilo>=1.5.0."),
    _spec("tabldm", "TALENT.model.methods.tabldm", "TabLDMMethod",
          _DEEP, _GPU, _PROBS, fit_role="backend_fit", cat_policy=("indices",),
          normalization="none", num_policy="none",
          supports_hpo=False,
          backend_distribution="Xiaomi-TabLDM",
          weights="Downloaded automatically by the `tabldm` package from Hugging Face "
                  "(occams/Xiaomi-TabLDM).",
          notes="Xiaomi-TabLDM (Sep 2026; external `tabldm`, installed from GitHub)."),
    _spec("exaone_tabular", "TALENT.model.methods.exaone_tabular", "EXAONETabularMethod",
          _DEEP, _GPU, _PROBS, fit_role="backend_fit", cat_policy=("indices",),
          normalization="none", num_policy="none",
          supports_hpo=False,
          backend_distribution="exaonetabular",
          weights="Downloaded automatically by the `exaonetabular` package from Hugging Face "
                  "(LG-AI-Research/EXAONE-Tabular).",
          notes="EXAONE-Tabular (LG AI Research, 2026; external `exaonetabular`, "
                "installed from GitHub, Python >= 3.11)."),
]


_METHODS_CLASSICAL = [
    _spec("dummy", "TALENT.model.classical_methods.dummy", "DummyMethod",
          _CLASSICAL, _CPU, _PROBS, cat_policy=_ALL_CAT_POLICIES,
          notes="Baseline: majority-class / mean predictor."),
    _spec("LogReg", "TALENT.model.classical_methods.logreg", "LogRegMethod",
          _CLASSICAL, _CPU, _PROBS, cat_policy=_ALL_CAT_POLICIES,
          supports_regression=False),
    _spec("LinearRegression", "TALENT.model.classical_methods.lr", "LinearRegressionMethod",
          _CLASSICAL, _CPU, _LABELS, cat_policy=_ALL_CAT_POLICIES,
          supports_classification=False, supports_hpo=False,
          notes="Regression-only; returns point estimates."),
    _spec("ElasticNet", "TALENT.model.classical_methods.elasticnet", "ElasticNetMethod",
          _CLASSICAL, _CPU, _LABELS, cat_policy=_ALL_CAT_POLICIES,
          supports_classification=False,
          notes="Regression-only; covers ridge (l1_ratio=0) and lasso (l1_ratio=1)."),
    _spec("LDA", "TALENT.model.classical_methods.lda", "LDAMethod",
          _CLASSICAL, _CPU, _PROBS, cat_policy=_ALL_CAT_POLICIES,
          supports_regression=False),
    _spec("xgboost", "TALENT.model.classical_methods.xgboost", "XGBoostMethod",
          _CLASSICAL, _CPU, _PROBS, cat_policy=_ALL_CAT_POLICIES,
          notes="GPU-capable when CUDA available (see utils.tune_hyper_parameters)."),
    _spec("catboost", "TALENT.model.classical_methods.catboost", "CatBoostMethod",
          _CLASSICAL, _CPU, _PROBS, cat_policy=("indices",),
          notes="Uses native categorical handling via cat_policy='indices'."),
    _spec("lightgbm", "TALENT.model.classical_methods.lightgbm", "LightGBMMethod",
          _CLASSICAL, _CPU, _PROBS, cat_policy=_ALL_CAT_POLICIES),
    _spec("DecisionTree", "TALENT.model.classical_methods.decisiontree", "DecisionTreeMethod",
          _CLASSICAL, _CPU, _PROBS, cat_policy=_ALL_CAT_POLICIES),
    _spec("RandomForest", "TALENT.model.classical_methods.randomforest", "RandomForestMethod",
          _CLASSICAL, _CPU, _PROBS, cat_policy=_ALL_CAT_POLICIES),
    _spec("ExtraTrees", "TALENT.model.classical_methods.extratrees", "ExtraTreesMethod",
          _CLASSICAL, _CPU, _PROBS, cat_policy=_ALL_CAT_POLICIES),
    _spec("AdaBoost", "TALENT.model.classical_methods.adaboost", "AdaBoostMethod",
          _CLASSICAL, _CPU, _PROBS, cat_policy=_ALL_CAT_POLICIES),
    _spec("HistGradientBoosting", "TALENT.model.classical_methods.histgradientboosting", "HistGradientBoostingMethod",
          _CLASSICAL, _CPU, _PROBS, cat_policy=_ALL_CAT_POLICIES,
          notes="Holds out part of the training partition for early stopping."),
    _spec("chimeraboost", "TALENT.model.classical_methods.chimeraboost", "ChimeraBoostMethod",
          _CLASSICAL, _CPU, _PROBS, cat_policy=("indices",),
          backend_distribution="chimeraboost",
          notes="Gradient boosting with oblivious trees and native categorical handling."),
    _spec("ngboost", "TALENT.model.classical_methods.ngboost", "NGBoostMethod",
          _CLASSICAL, _CPU, _PROBS, cat_policy=_ALL_CAT_POLICIES,
          backend_distribution="ngboost",
          notes="Natural gradient boosting of a full predictive distribution (normal for regression)."),
    _spec("ebm", "TALENT.model.classical_methods.ebm", "EBMMethod",
          _CLASSICAL, _CPU, _PROBS, cat_policy=("indices",),
          backend_distribution="interpret-core",
          notes="Explainable Boosting Machine; glass-box additive model with pairwise interactions."),
    _spec("aplr", "TALENT.model.classical_methods.aplr", "APLRMethod",
          _CLASSICAL, _CPU, _PROBS, cat_policy=("indices",),
          backend_distribution="aplr",
          notes="Automatic Piecewise Linear Regression; interpretable when max_interaction_level is low."),
    _spec("figs", "TALENT.model.classical_methods.figs", "FIGSMethod",
          _CLASSICAL, _CPU, _PROBS, cat_policy=_ALL_CAT_POLICIES,
          backend_distribution="imodels",
          notes="Fast Interpretable Greedy-Tree Sums; a small sum of shallow trees."),
    _spec("scorecard", "TALENT.model.classical_methods.scorecard", "ScorecardMethod",
          _CLASSICAL, _CPU, _PROBS, cat_policy=("indices",),
          backend_distribution="optbinning",
          max_classes=2,
          notes="Weight-of-evidence scorecard. Binary classification and regression only."),
    _spec("svm", "TALENT.model.classical_methods.svm", "SvmMethod",
          _CLASSICAL, _CPU, _PROBS, cat_policy=_ALL_CAT_POLICIES,
          notes="LinearSVC + CalibratedClassifierCV for probability calibration."),
    _spec("knn", "TALENT.model.classical_methods.knn", "KnnMethod",
          _CLASSICAL, _CPU, _PROBS, cat_policy=_ALL_CAT_POLICIES),
    _spec("NCM", "TALENT.model.classical_methods.ncm", "NCMMethod",
          _CLASSICAL, _CPU, _PROBS, cat_policy=_ALL_CAT_POLICIES,
          supports_regression=False, supports_hpo=False,
          notes="Nearest class mean with softmax over negative distances."),
    _spec("NaiveBayes", "TALENT.model.classical_methods.naivebayes", "NaiveBayesMethod",
          _CLASSICAL, _CPU, _PROBS, cat_policy=_ALL_CAT_POLICIES,
          supports_regression=False, supports_hpo=False),
    _spec("rfm", "TALENT.model.classical_methods.rfm", "RFMMethod",
          _CLASSICAL, _GPU, _PROBS, cat_policy=("ohe",), normalization="standard",
          notes="RFM (Recursive Feature Machines). GPU-accelerated kernel method."),
    _spec("xrfm", "TALENT.model.classical_methods.xrfm", "XRFMMethod",
          _CLASSICAL, _GPU, _PROBS, cat_policy=("ohe",), normalization="standard",
          notes="xRFM (RFMs + adaptive tree structure)."),
]


# Master registry: name -> MethodSpec
METHOD_REGISTRY: Dict[str, MethodSpec] = {
    spec.name: spec for spec in (_METHODS_DEEP + _METHODS_CLASSICAL)
}


# ----------------------------------------------------------------------------
#  Public lookup helpers
# ----------------------------------------------------------------------------

def get_method_spec(name: str) -> MethodSpec:
    """Return the MethodSpec for `name`, or raise KeyError with a helpful list."""
    if name not in METHOD_REGISTRY:
        # Be lenient about case for a couple of historical name variants.
        for canonical in METHOD_REGISTRY:
            if canonical.lower() == name.lower():
                return METHOD_REGISTRY[canonical]
        raise KeyError(
            f"Unknown method {name!r}. Available: "
            f"{sorted(METHOD_REGISTRY.keys())}"
        )
    return METHOD_REGISTRY[name]


def get_method_class(name: str):
    """Return the method class (lazy import). Replaces the if/elif chain."""
    return get_method_spec(name).get_class()


def list_methods(
    *,
    architecture: Optional[Architecture] = None,
    hardware: Optional[Hardware] = None,
    supports_regression: Optional[bool] = None,
    supports_classification: Optional[bool] = None,
    supports_hpo: Optional[bool] = None,
) -> List[MethodSpec]:
    """List registered methods, optionally filtered by capability.

    Each filter is applied only if the kwarg is non-None.
    """
    out: List[MethodSpec] = []
    for spec in METHOD_REGISTRY.values():
        if architecture is not None and spec.architecture != architecture:
            continue
        if hardware is not None and spec.hardware != hardware:
            continue
        if supports_regression is not None and spec.supports_regression != supports_regression:
            continue
        if supports_classification is not None and spec.supports_classification != supports_classification:
            continue
        if supports_hpo is not None and spec.supports_hpo != supports_hpo:
            continue
        out.append(spec)
    return out


def deep_method_names() -> List[str]:
    """All deep-method names, in registration order. Used for argparse choices."""
    return [s.name for s in _METHODS_DEEP]


def classical_method_names() -> List[str]:
    """All classical-method names, in registration order. Used for argparse choices."""
    return [s.name for s in _METHODS_CLASSICAL]


def all_method_names() -> List[str]:
    return deep_method_names() + classical_method_names()

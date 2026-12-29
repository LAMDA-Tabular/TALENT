"""TabPFN v2.6 method.

TabPFN v2.6 (PriorLabs, 2026) follows v2.5 and precedes v3. Like both, it is
distributed through the upstream `tabpfn>=8.0.0` package. The wrapper shares its
implementation with the v3 wrapper and only pins a different ``ModelVersion``
(``V2_6``).

Setup:
    pip install -U 'tabpfn>=8.0.0'
"""

from TALENT.model.methods.tabpfn_v3 import TabPFNv3Method


class TabPFNv2_6Method(TabPFNv3Method):
    """TabPFN v2.6, pinned via ``ModelVersion.V2_6``."""

    MODEL_VERSION = "V2_6"
    DEFAULT_CLASSIFICATION_ESTIMATORS = 8
    MODEL_NAME = "TabPFN v2.6"
    PACKAGE_REQUIREMENT = "tabpfn>=8.0.0"
    # The default constructor would load a different model: fail loudly instead.
    ALLOW_UNPINNED_FALLBACK = False

# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
import os
import sys
from importlib.util import find_spec
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


# -- Project information -----------------------------------------------------

project = "LAMDA-TALENT"
copyright = "2024, Siyang Liu, Haorun Cai, Qile Zhou, Han-Jia Ye"
author = "Siyang Liu"


# -- General configuration ---------------------------------------------------

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "_ext")))

extensions = [
    "talent_registry",
    "sphinx.ext.duration",
    "sphinx.ext.doctest",
    "sphinx.ext.autodoc",
    'sphinx.ext.napoleon',
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
]

# Autodoc configuration
autodoc_default_options = {
    'members': True,
    'undoc-members': True,
    'show-inheritance': True,
    'ignore-module-all': True,
}

# Mock imports for packages that might not be available during doc build
autodoc_mock_imports = [
    'torch', 'torchvision', 'sklearn', 'numpy', 'pandas', 'scipy',
    'xgboost', 'lightgbm', 'catboost', 'optuna', 'faiss',
    'interpret', 'aplr', 'chimeraboost', 'imodels', 'optbinning', 'ngboost',
    'category_encoders', 'tqdm', 'matplotlib', 'seaborn', 'delu',
    'einops', 'qhoptim', 'statsmodels', 'patsy'
]
autodoc_mock_imports = [name for name in autodoc_mock_imports if find_spec(name) is None]

# Continue on import errors
# A normal autodoc mock has no class-level Function.apply, and its version
# cannot be compared to strings. These are needed at import time by the model
# API pages. Keep the stand-ins local to a documentation build without torch.
if "torch" in autodoc_mock_imports:
    from sphinx.ext.autodoc.mock import mock

    with mock(["torch"]):
        import torch
        import torch.autograd
        import torch.serialization

    class _AutogradFunction:
        apply = None

    torch.__version__ = "0"
    torch.autograd.Function = _AutogradFunction
    # tabpfn_checkpoint pickles both integers at import time. Sphinx's
    # dynamic mock objects cannot be pickled.
    torch.serialization.MAGIC_NUMBER = 0
    torch.serialization.PROTOCOL_VERSION = 0
    sys.modules["torch"] = torch
    sys.modules["torch.autograd"] = torch.autograd
    sys.modules["torch.serialization"] = torch.serialization

autodoc_inherit_docstrings = True
autoclass_content = 'both'

intersphinx_timeout = 10
intersphinx_mapping = {
    "rtd": ("https://docs.readthedocs.com/platform/stable/", None),
    "python": ("https://docs.python.org/3/", None),
    "sphinx": ("https://www.sphinx-doc.org/en/master/", None),
    "sklearn": ("https://scikit-learn.org/stable/", None),
    "torch": ("https://docs.pytorch.org/docs/stable/", None),
}
intersphinx_disabled_domains = []

templates_path = ["_templates"]

# -- Options for EPUB output
epub_show_urls = "footnote"

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = "sphinx_rtd_theme"
html_baseurl = "https://lamda-tabular.github.io/TALENT/"

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = []

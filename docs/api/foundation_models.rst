Foundation models and ensembles
================================

Choose an ID from :doc:`/methods`, then check :doc:`/dependencies` before
running the model. The registry describes the TALENT adapter. Backend
versions, checkpoint licences and hardware requirements can differ by release.

.. code-block:: python

   import TALENT

   spec = TALENT.get_method_spec("tabpoint")
   print(spec.supports_classification, spec.supports_regression)
   print(spec.weights)
   print(spec.preflight())

Preflight checks local package metadata. It does not load weights or test
access to a gated model. To keep a method's other defaults when changing one
option, start with ``TALENT.build_args(method_id).config``.

TabSwift on wide tables
-----------------------

:ref:`TabSwift <method-tabswift>` removes features that are constant on the
training split. At least one varying feature is required. With the default
``general.feature_reduction="balanced"``, every member uses all remaining
features up to 100. On wider tables each member takes 100 distinct columns,
preferring those used least often by previous members. The seed breaks ties
and determines column order. Each member reuses its training columns at
prediction time.

Set ``feature_reduction`` to ``"pca"`` for a quantile transform and a shared
projection fitted on training data, with at most 100 components. This example
requests the default ensemble size and switches to PCA on wide inputs.

.. code-block:: python

   import TALENT

   config = TALENT.build_args("tabswift").config
   config["general"].update(feature_reduction="pca", n_estimators=16)
   result = TALENT.run_from_dataset("tabswift", "bank", "./example_datasets",
                                    config=config)
   print(result.provenance["fitted_n_estimators"])

The requested count is an upper bound. The fitted count above refers to the
last seed. For per-seed counts, set ``measure=True`` and inspect
``result.measurements``. The training-row budget in :doc:`/methods` is
independent of the feature limit. See :doc:`core` for ``general.sample_size``.

Checkpoints and ensembles
-------------------------

Set ``config["general"]["model_path"]`` to a local path. The CLI flag
``--model_path`` controls run artifacts. It does not select pretrained weights.

.. list-table:: Local checkpoint inputs
   :header-rows: 1

   * - Methods
     - Expected input
   * - :ref:`TabPOINT <method-tabpoint>`
     - Directory with ``config.json`` and ``model.safetensors``. Accept the gated model terms before downloading.
   * - :ref:`LightPFN 2 <method-lightpfn>` and :ref:`RefineICL-2 <method-refineicl_v2>`
     - Task directory. Select the classification or regression release that matches the data.
   * - :ref:`TabSil <method-tabsil>`, :ref:`TabH2O <method-tabh2o>` and :ref:`FTFM <method-ftfm>`
     - Model directory. TabH2O needs ``config.json`` and ``model.safetensors``.
   * - :ref:`Lattice <method-lattice>`, :ref:`Lattice-tiny <method-lattice_tiny>` and :ref:`TabAbax <method-tababax>`
     - Checkpoint file matching the task and model size. Both Lattice adapters request eight members by default.
   * - TabSwift, :ref:`FirePFN <method-firepfn>` and :ref:`iLTM <method-iltm>`
     - Checkpoint file. FirePFN requires the verified release and a CUDA GPU.

For example, to run TabPOINT after installing the backend and obtaining its
weights, replace the directory below with the path to the downloaded model.

.. code-block:: python

   import TALENT

   config = TALENT.build_args("tabpoint").config
   config.setdefault("general", {})["model_path"] = "/path/to/tabpoint"
   result = TALENT.run_from_dataset("tabpoint", "bank", "./example_datasets",
                                    config=config)

* :ref:`TabPFN-2.6 <method-tabpfn_v2_6>` explicitly selects ``V2_6``. The adapter
  fails if the installed backend cannot select that release. See the catalogue
  for the default row budgets of each TabPFN version.
* TabPOINT has a fixed view count and rejects ``general.n_estimators``.
  Use ``general.mode="fast"`` to halve the count.
* TabPFN-2.6, TabSil, TabH2O, FTFM, TabAbax, LightPFN 2 and iLTM default to eight members.
  FirePFN defaults to two. Change ``general.n_estimators`` to override the
  count. TabSil supports up to 160 classes. FTFM and FirePFN support
  classification only. FTFM uses error-correcting output codes above ten classes.
* RefineICL-2 defaults to ``general.thinking=False``. Set it to ``True`` to
  enable thinking. This adapter rejects ``general.n_estimators``.
* :ref:`TabDPT-Turbo <method-tabdpt_turbo>` shares one sampled context across
  queries. Install the 1.2.x backend separately from :ref:`TabDPT 1.3 <method-tabdpt_v1_3>`.
  The adapter accepts either ``general.model_weight_path`` or ``general.model_path``
  for a checkpoint file when the backend exposes ``model_weight_path``.
  Conflicting paths raise an error.

Fine-tuning and model selection
-------------------------------

**iLTM** fine-tunes on the dataset and supports classification with up to
100 classes and regression. Use ``config["model"]`` for estimator options.
With validation data it can use early stopping. Set ``tune=True`` for TALENT's
search and specify ``general.n_estimators`` to fix the ensemble size during
tuning. Choose either a single local file or a ``model.checkpoint_mix``
recipe. For a mixed run, ``result.provenance["checkpoint_members"]`` records
the fitted order, including repeats. For per-seed member hashes, set
``measure=True, hash_checkpoint=True``.

**TabPack** trains multiple MLPs in parallel. It samples their hyperparameters
inside a fit and uses validation data for early stopping and ensemble
selection. Supply a validation split, pass estimator options under
``config["model"]`` and keep ``tune=False``. See :ref:`TabPack <method-tabpack>`
for its configuration file.

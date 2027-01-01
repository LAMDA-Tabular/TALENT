Using TALENT
============

Install from a source checkout to run the bundled examples.

.. code-block:: bash

   git clone https://github.com/LAMDA-Tabular/TALENT.git
   cd TALENT
   python -m pip install -e .

Reproducing earlier runs
------------------------

Record the TALENT commit, backend versions, checkpoint identifier, data splits,
seeds and fitted configuration. Use the same versions to replay a published
run. Changes to preprocessing, training or probability calculations can affect
predictions even with identical hyperparameters. For example, the bundled
``tabpfn_v2`` regressor now interpolates probability within each interval
relative to its left edge. Separately versioned TabPFN packages do not use
this bundled implementation.

Python API
----------

From the checkout root, run logistic regression on the bundled bank dataset:

.. code-block:: python

   import TALENT

   result = TALENT.run_from_dataset("LogReg", "bank", "./example_datasets")
   print(dict(zip(result.metric_names, result.metrics)))
   print(result.predict_proba.shape)

For data already in memory, pass the training and validation splits, test
split and dataset metadata to ``TALENT.run(method, train_val, test, info)``.
Both entry points return a ``RunResult``. For classifiers with probabilistic
outputs, ``predict_proba`` has one column per class. Classification uses argmax
by default. Pass ``tune_threshold=True`` or use the CLI flag ``--tune_threshold``
to select a binary threshold on validation F1. Regressors return predictions
in target units.

To evaluate several folds, call
``TALENT.cross_validate_from_dataset("LogReg", "bank", "./example_datasets", cv=5)``.
This reads only the original training and validation files. The dataset's test
files can stay separate until the final evaluation. Ordinary runs use the
supplied split. A larger ``seed_num`` repeats that split with different model
seeds, and ``tune=True`` uses its validation rows for hyperparameter selection.
For inner-fold hyperparameter search, pass ``tune=True, hpo_cv=3`` to a
cross-validation call and choose a method with HPO enabled in :doc:`methods`.
For binary probability models, ``threshold_cv=3`` selects a threshold from
inner-fold predictions. Omit a fixed ``decision_threshold`` when using it.
Use ``resume_dir`` to resume completed folds. See :doc:`api/core` for details.

Use ``TALENT.get_method_spec(name)`` to check supported tasks, preprocessing,
hyperparameter tuning and weights. Calling ``spec.preflight()`` reads local
package metadata. See :doc:`dependencies` for optional backends and
:doc:`methods` for model descriptions.

Command-line experiments
------------------------

From the same checkout root:

.. code-block:: bash

   python test/train_model_classical.py --model_type LogReg --dataset bank --dataset_path example_datasets --seed_num 1
   python test/train_model_deep.py --model_type mlp --dataset bank --dataset_path example_datasets --seed_num 1 --max_epoch 1

The launchers print metrics and write run artifacts below ``--model_path``.
Pass ``--help`` to the relevant launcher for its options.

Adding a method
---------------

Implement the adapter under ``TALENT/model/methods/`` or
``TALENT/model/classical_methods/`` and register it in
``TALENT/model/method_registry.py``. Add matching JSON files under
``TALENT/configs/default/`` and ``TALENT/configs/opt_space/``. The Python
runner and both CLI launchers use the registry for method selection.
Sphinx generates the method tables and adapter entries from the same
registry. Document optional packages in :doc:`dependencies` and add any
method-specific setup to :doc:`api/foundation_models` or a classical
implementation page.

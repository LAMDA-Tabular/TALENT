xRFM
====

xRFM uses an adaptive tree to fit Recursive Feature Machines on local subsets. The adapter restores the tree state with the training features before predicting.

Install ``xrfm>=0.3.5``. Use one-hot categorical encoding and standard
normalization. The Python runner applies these constraints automatically.
For example, to change the kernel bandwidth while keeping the remaining defaults,

.. code-block:: python

   import TALENT

   config = TALENT.build_args("xrfm").config
   config["model"]["bandwidth"] = 5.0
   result = TALENT.run_from_dataset("xrfm", "bank", "./example_datasets",
                                    config=config)

Both classification and regression use validation data during fitting.
The low-level ``predict(data, info, model_name)`` reads the seed's
``best-val-<seed>.pt`` file and returns metric values, metric names and
class probabilities or regression predictions in the original units.
The ``model_name`` argument does not select another file.

.. automodule:: TALENT.model.classical_methods.xrfm
   :members:
   :undoc-members:
   :show-inheritance:

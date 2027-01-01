====================================
Benchmark Datasets
====================================

TALENT includes a collection of benchmark datasets designed to cover a wide range of tasks, domains, and dataset sizes. These datasets are essential for evaluating the performance of various machine learning models provided in TALENT.

==========================
Available Datasets
==========================

TALENT supports a core benchmark of **300 datasets** across various task types, including:

- Binary classification
- Multi-class classification
- Regression

These datasets span different domains and sizes, ensuring comprehensive benchmarking of models on tabular data.

==========================
Downloading Datasets
==========================

Download the 300 benchmark datasets from either source.

- `Hugging Face archive <https://huggingface.co/datasets/LAMDA-Tabular/TALENT/resolve/main/dataset-latest.zip?download=true>`_

- `Download Datasets from Google Drive <https://drive.google.com/drive/folders/1j1zt3zQIo8dO6vkO-K-WE6pSrl71bf0z?usp=drive_link>`_

Once downloaded, place the datasets in the appropriate directory as described below.

==========================
Dataset Structure
==========================

Each dataset consists of the following files:

1. **Numeric features**: `N_train.npy`, `N_val.npy`, `N_test.npy` (can be omitted if there are no numeric features).
2. **Categorical features**: `C_train.npy`, `C_val.npy`, `C_test.npy` (can be omitted if there are no categorical features).
3. **Labels**: `y_train.npy`, `y_val.npy`, `y_test.npy`.
4. **Dataset metadata**: `info.json`, which must include the following fields:
   
   .. code-block:: json

      {
        "task_type": "regression",
        "n_num_features": 10,
        "n_cat_features": 10
      }
   
   **Note:** task_type can be "regression", "multiclass", or "binclass"
   

==========================
Placing Datasets
==========================

Place each dataset in its own directory. Pass the parent directory with
``--dataset_path`` and its folder name with ``--dataset``. For example,
``example_datasets/bank/`` in the repository contains a complete dataset.

==========================
Using Datasets
==========================

From the repository root, train logistic regression on the bundled bank dataset:

.. code-block:: bash

   python test/train_model_classical.py --model_type LogReg --dataset_path example_datasets --dataset bank --seed_num 1

To use your own dataset, put its split arrays and ``info.json`` in a folder with
the same structure and pass the new path and folder name to the launcher.

==========================
Task Types
==========================

TALENT supports the following task types:

- **Binary Classification**: A task where there are two possible labels for each instance.
- **Multi-class Classification**: A task where there are more than two possible labels for each instance.
- **Regression**: A task where the goal is to predict a continuous value.

Ensure that the `info.json` file for each dataset correctly specifies the task type.

==========================
Conclusion
==========================

The benchmark datasets in TALENT offer a comprehensive set of challenges for evaluating models on tabular data. You can easily add, modify, and use datasets in TALENT by following the structure and instructions provided above. For any additional datasets, follow the same format and place them in the correct directory.
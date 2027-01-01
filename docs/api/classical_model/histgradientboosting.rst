====================================
HistGradientBoosting
====================================

HistGradientBoosting classical method implementation.

HistGradientBoosting is gradient boosting on binned features. By default it holds out part of the training partition for early stopping. The validation partition only scores tuning trials.

If the training fold cannot support an internal stratified split, the classifier warns and disables early stopping for that fold. The next fold uses the original configuration.

.. automodule:: TALENT.model.classical_methods.histgradientboosting
   :members:
   :undoc-members:
   :show-inheritance:

.. class:: HistGradientBoostingMethod
   :noindex:

   HistGradientBoosting method for classification and regression tasks.

   **Key Features:**

   - Uses HistGradientBoostingClassifier for classification and HistGradientBoostingRegressor for regression
   - Inherits from the KnnMethod class
   - Supports binary and multiclass classification
   - Uses the scikit-learn implementation
   - Shares its preprocessing with Random Forest
   - Saves the trained model to a pickle file for later use

   .. method:: __init__(args, is_regression)
      :noindex:

      Initialize the HistGradientBoosting method.

      **Parameters:**

      * **args** (*object*) -- Configuration arguments containing model settings
      * **is_regression** (*bool*) -- Whether the task is regression (True) or classification (False)

   .. method:: construct_model(model_config=None)
      :noindex:

      Construct the HistGradientBoosting model instance.

      **Parameters:**

      * **model_config** (*dict, optional*) -- Model configuration parameters for HistGradientBoosting

      **Model Creation:**

      - For classification: creates `HistGradientBoostingClassifier`
      - For regression: creates `HistGradientBoostingRegressor`

   .. method:: fit(data, info, train=True, config=None)
      :noindex:

      Train the HistGradientBoosting model on the provided data.

      **Parameters:**

      * **data** (*tuple*) -- Tuple containing (N, C, y) where N is numerical features, C is categorical features, y is labels
      * **info** (*dict*) -- Dataset information
      * **train** (*bool, default=True*) -- Set ``train=False`` to restore the fitted estimator using the same training data, configuration, save path and seed.
      * **config** (*dict, optional*) -- Additional configuration parameters

      **Returns:**

      * **time_cost** (*float or None*) -- Training time in seconds, or ``None`` when training is disabled

      **Training Process:**

      1. **Data Preprocessing:** Handles missing values, categorical encoding, normalization
      2. **Model Training:** Fits the ensemble to the training partition
      3. **Model Saving:** Saves the trained model to disk for later use

   .. method:: predict(data, info, model_name)
      :noindex:

      Make predictions using the trained HistGradientBoosting model.

      **Parameters:**

      * **data** (*tuple*) -- Tuple containing (N, C, y) where N is numerical features, C is categorical features, y is labels
      * **info** (*dict*) -- Dataset information
      * **model_name** (*str*) -- Accepted for compatibility. Prediction uses the fitted estimator in memory and ignores this argument.

      **Returns:**

      A tuple ``(metric_values, metric_names, predictions)``. The predictions contain class probabilities or regression values in the original target units.

      **Prediction Process:**

      1. **Data Preprocessing:** Applies same preprocessing as training data
      2. **Prediction:** Generates predictions using the fitted model
      3. **Output:** Returns probabilities for classification or values for regression

**Evaluation Metrics:**

- **For regression:** returns MAE, R2, RMSE metrics
- **For classification:** returns Accuracy, Avg_Recall, Avg_Precision, F1, LogLoss, AUC, Brier and ECE

**References:**

``[1] Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825-2830.``

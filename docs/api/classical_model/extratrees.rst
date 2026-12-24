====================================
Extra Trees
====================================

Extra Trees classical method implementation.

Extra Trees grows an ensemble of decision trees. Each split picks the best of several randomly drawn thresholds, which lowers the variance of the ensemble and the cost of a split.

.. automodule:: TALENT.model.classical_methods.extratrees
   :members:
   :undoc-members:
   :show-inheritance:

.. class:: ExtraTreesMethod
   :noindex:

   Extra Trees method for classification and regression tasks.
   
   **Key Features:**
   
   - Uses ExtraTreesClassifier for classification and ExtraTreesRegressor for regression
   - Inherits from the KnnMethod class
   - Supports binary and multiclass classification
   - Uses the scikit-learn implementation
   - Shares its preprocessing with Random Forest
   - Saves the trained model to a pickle file for later use

   .. method:: __init__(args, is_regression)
      :noindex:
      
      Initialize the Extra Trees method.
      
      **Parameters:**
      
      * **args** (*object*) -- Configuration arguments containing model settings
      * **is_regression** (*bool*) -- Whether the task is regression (True) or classification (False)

   .. method:: construct_model(model_config=None)
      :noindex:
      
      Construct the Extra Trees model instance.
      
      **Parameters:**
      
      * **model_config** (*dict, optional*) -- Model configuration parameters for Extra Trees
      
      **Model Creation:**
      
      - For classification: creates `ExtraTreesClassifier`
      - For regression: creates `ExtraTreesRegressor`

   .. method:: fit(data, info, train=True, config=None)
      :noindex:
      
      Train the Extra Trees model on the provided data.
      
      **Parameters:**
      
      * **data** (*tuple*) -- Tuple containing (N, C, y) where N is numerical features, C is categorical features, y is labels
      * **info** (*dict*) -- Dataset information
      * **train** (*bool, default=True*) -- Whether to train the model or just load from checkpoint
      * **config** (*dict, optional*) -- Additional configuration parameters
      
      **Returns:**
      
      * **time_cost** (*float*) -- Training time in seconds
      
      **Training Process:**
      
      1. **Data Preprocessing:** Handles missing values, categorical encoding, normalization
      2. **Model Training:** Fits the ensemble to the training partition
      3. **Model Saving:** Saves the trained model to disk for later use

   .. method:: predict(data, info, model_name)
      :noindex:
      
      Make predictions using the trained Extra Trees model.
      
      **Parameters:**
      
      * **data** (*tuple*) -- Tuple containing (N, C, y) where N is numerical features, C is categorical features, y is labels
      * **info** (*dict*) -- Dataset information
      * **model_name** (*str*) -- Name of the model for saving/loading
      
      **Returns:**
      
      A tuple ``(metric_values, metric_names, predictions)``. The predictions contain class probabilities or regression values in the original target units.
      
      **Prediction Process:**
      
      1. **Data Preprocessing:** Applies same preprocessing as training data
      2. **Model Loading:** Loads the trained Extra Trees model
      3. **Prediction:** Generates predictions using the fitted model
      4. **Output:** Returns probabilities for classification or values for regression

**Evaluation Metrics:**

- **For regression:** returns MAE, R2, RMSE metrics
- **For classification:** returns Accuracy, Avg_Recall, Avg_Precision, F1, LogLoss, AUC, Brier and ECE

**References:**

``[1] Geurts, P., Ernst, D., & Wehenkel, L. (2006). Extremely randomized trees. Machine Learning, 63(1), 3-42.``

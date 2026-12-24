====================================
APLR
====================================

APLR classical method implementation.

Automatic Piecewise Linear Regression boosts piecewise linear basis functions and their interactions into one regression equation. The model can be read term by term when ``max_interaction_level`` is low.

.. automodule:: TALENT.model.classical_methods.aplr
   :members:
   :undoc-members:
   :show-inheritance:

.. class:: APLRMethod
   :noindex:

   APLR method for classification and regression tasks.
   
   **Key Features:**
   
   - Uses APLRClassifier for classification and APLRRegressor for regression
   - Inherits from the NativeCategoricalMethod class
   - Supports binary and multiclass classification
   - Requires ``pip install "aplr>=10.26.0"``
   - Passes categorical features to the backend as strings
   - Saves the trained model to a pickle file for later use

   .. method:: __init__(args, is_regression)
      :noindex:
      
      Initialize the APLR method.
      
      **Parameters:**
      
      * **args** (*object*) -- Configuration arguments containing model settings
      * **is_regression** (*bool*) -- Whether the task is regression (True) or classification (False)

   .. method:: construct_model(model_config=None)
      :noindex:
      
      Construct the APLR model instance.
      
      **Parameters:**
      
      * **model_config** (*dict, optional*) -- Model configuration parameters for APLR
      
      **Model Creation:**
      
      - For classification: creates `APLRClassifier`
      - For regression: creates `APLRRegressor`

   .. method:: fit(data, info, train=True, config=None)
      :noindex:
      
      Train the APLR model on the provided data.
      
      **Parameters:**
      
      * **data** (*tuple*) -- Tuple containing (N, C, y) where N is numerical features, C is categorical features, y is labels
      * **info** (*dict*) -- Dataset information
      * **train** (*bool, default=True*) -- Whether to train the model or just load from checkpoint
      * **config** (*dict, optional*) -- Additional configuration parameters
      
      **Returns:**
      
      * **time_cost** (*float*) -- Training time in seconds
      
      **Training Process:**
      
      1. **Data Preprocessing:** Handles missing values and builds a DataFrame with string categories
      2. **Model Training:** Fits the model to the training partition and uses the validation partition to select the number of boosting steps. Without one, the backend runs its own cross-validation
      3. **Model Saving:** Saves the trained model to disk for later use

   .. method:: predict(data, info, model_name)
      :noindex:
      
      Make predictions using the trained APLR model.
      
      **Parameters:**
      
      * **data** (*tuple*) -- Tuple containing (N, C, y) where N is numerical features, C is categorical features, y is labels
      * **info** (*dict*) -- Dataset information
      * **model_name** (*str*) -- Name of the model for saving/loading
      
      **Returns:**
      
      A tuple ``(metric_values, metric_names, predictions)``. The predictions contain class probabilities or regression values in the original target units.
      
      **Prediction Process:**
      
      1. **Data Preprocessing:** Applies same preprocessing as training data
      2. **Model Loading:** Loads the trained APLR model
      3. **Prediction:** Generates predictions using the fitted model
      4. **Output:** Returns probabilities for classification or values for regression

**Evaluation Metrics:**

- **For regression:** returns MAE, R2, RMSE metrics
- **For classification:** returns Accuracy, Avg_Recall, Avg_Precision, F1, LogLoss, AUC, Brier and ECE

**References:**

``[1] von Ottenbreit, M., & De Bin, R. (2024). Automatic piecewise linear regression. Computational Statistics, 39, 1867-1907.``

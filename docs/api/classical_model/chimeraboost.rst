====================================
ChimeraBoost
====================================

ChimeraBoost classical method implementation.

ChimeraBoost is a gradient boosting library with oblivious trees and ordered target statistics for categorical features.

.. automodule:: TALENT.model.classical_methods.chimeraboost
   :members:
   :undoc-members:
   :show-inheritance:

.. class:: ChimeraBoostMethod
   :noindex:

   ChimeraBoost method for classification and regression tasks.
   
   **Key Features:**
   
   - Uses ChimeraBoostClassifier for classification and ChimeraBoostRegressor for regression
   - Inherits from the NativeCategoricalMethod class
   - Supports binary and multiclass classification
   - Requires ``pip install "chimeraboost>=0.30.0"``
   - Handles categorical features without prior encoding
   - Saves the trained model to a pickle file for later use

   .. method:: __init__(args, is_regression)
      :noindex:
      
      Initialize the ChimeraBoost method.
      
      **Parameters:**
      
      * **args** (*object*) -- Configuration arguments containing model settings
      * **is_regression** (*bool*) -- Whether the task is regression (True) or classification (False)

   .. method:: construct_model(model_config=None)
      :noindex:
      
      Construct the ChimeraBoost model instance.
      
      **Parameters:**
      
      * **model_config** (*dict, optional*) -- Model configuration parameters for ChimeraBoost
      
      **Model Creation:**
      
      - For classification: creates `ChimeraBoostClassifier`
      - For regression: creates `ChimeraBoostRegressor`

   .. method:: fit(data, info, train=True, config=None)
      :noindex:
      
      Train the ChimeraBoost model on the provided data.
      
      **Parameters:**
      
      * **data** (*tuple*) -- Tuple containing (N, C, y) where N is numerical features, C is categorical features, y is labels
      * **info** (*dict*) -- Dataset information
      * **train** (*bool, default=True*) -- Whether to train the model or just load from checkpoint
      * **config** (*dict, optional*) -- Additional configuration parameters
      
      **Returns:**
      
      * **time_cost** (*float*) -- Training time in seconds
      
      **Training Process:**
      
      1. **Data Preprocessing:** Handles missing values and builds a DataFrame with string categories
      2. **Model Training:** Fits the model to the training partition with early stopping on the validation partition
      3. **Model Saving:** Saves the trained model to disk for later use

   .. method:: predict(data, info, model_name)
      :noindex:
      
      Make predictions using the trained ChimeraBoost model.
      
      **Parameters:**
      
      * **data** (*tuple*) -- Tuple containing (N, C, y) where N is numerical features, C is categorical features, y is labels
      * **info** (*dict*) -- Dataset information
      * **model_name** (*str*) -- Name of the model for saving/loading
      
      **Returns:**
      
      A tuple ``(metric_values, metric_names, predictions)``. The predictions contain class probabilities or regression values in the original target units.
      
      **Prediction Process:**
      
      1. **Data Preprocessing:** Applies same preprocessing as training data
      2. **Model Loading:** Loads the trained ChimeraBoost model
      3. **Prediction:** Generates predictions using the fitted model
      4. **Output:** Returns probabilities for classification or values for regression

**Evaluation Metrics:**

- **For regression:** returns MAE, R2, RMSE metrics
- **For classification:** returns Accuracy, Avg_Recall, Avg_Precision, F1, LogLoss, AUC, Brier and ECE

**References:**

``[1] ChimeraBoost repository: https://github.com/bbstats/chimeraboost``

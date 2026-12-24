====================================
Scorecard
====================================

Scorecard classical method implementation.

A scorecard bins every feature and fits a linear model to the bins. Binary classification uses weight of evidence, logistic regression and points, where a higher score means a lower probability of class 1. Regression uses the mean target per bin and ridge regression. After fitting, `method.model.table()` returns the scorecard. The bin edges refer to the preprocessed features, so set `normalization="none"` to read them in the original units. A feature that separates the two classes perfectly has no finite weight of evidence. It ends up in one bin and does not contribute.

.. automodule:: TALENT.model.classical_methods.scorecard
   :members:
   :undoc-members:
   :show-inheritance:

.. class:: ScorecardMethod
   :noindex:

   Scorecard method for classification and regression tasks.
   
   **Key Features:**
   
   - Uses optbinning's Scorecard with logistic regression for classification and ridge regression for regression
   - Inherits from the NativeCategoricalMethod class
   - Supports binary classification and regression
   - Uses the implementation of the optional `optbinning` package
   - Receives categorical features as strings
   - Saves the trained model to a pickle file for later use

   .. method:: __init__(args, is_regression)
      :noindex:
      
      Initialize the Scorecard method.
      
      **Parameters:**
      
      * **args** (*object*) -- Configuration arguments containing model settings
      * **is_regression** (*bool*) -- Whether the task is regression (True) or classification (False)

   .. method:: construct_model(model_config=None)
      :noindex:
      
      Construct the Scorecard model instance.
      
      **Parameters:**
      
      * **model_config** (*dict, optional*) -- Model configuration parameters for Scorecard
      
      **Model Creation:**
      
      - Creates `Scorecard` for a binary or continuous target

   .. method:: fit(data, info, train=True, config=None)
      :noindex:
      
      Train the Scorecard model on the provided data.
      
      **Parameters:**
      
      * **data** (*tuple*) -- Tuple containing (N, C, y) where N is numerical features, C is categorical features, y is labels
      * **info** (*dict*) -- Dataset information
      * **train** (*bool, default=True*) -- Whether to train the model or just load from checkpoint
      * **config** (*dict, optional*) -- Additional configuration parameters
      
      **Returns:**
      
      * **time_cost** (*float*) -- Training time in seconds
      
      **Training Process:**
      
      1. **Data Preprocessing:** Handles missing values, categorical encoding, normalization
      2. **Model Training:** Fits the model to the training partition
      3. **Model Saving:** Saves the trained model to disk for later use

   .. method:: predict(data, info, model_name)
      :noindex:
      
      Make predictions using the trained Scorecard model.
      
      **Parameters:**
      
      * **data** (*tuple*) -- Tuple containing (N, C, y) where N is numerical features, C is categorical features, y is labels
      * **info** (*dict*) -- Dataset information
      * **model_name** (*str*) -- Name of the model for saving/loading
      
      **Returns:**
      
      A tuple ``(metric_values, metric_names, predictions)``. The predictions contain class probabilities or regression values in the original target units.
      
      **Prediction Process:**
      
      1. **Data Preprocessing:** Applies same preprocessing as training data
      2. **Model Loading:** Loads the trained Scorecard model
      3. **Prediction:** Generates predictions using the fitted model
      4. **Output:** Returns probabilities for classification or values for regression

**Evaluation Metrics:**

- **For regression:** returns MAE, R2, RMSE metrics
- **For classification:** returns Accuracy, Avg_Recall, Avg_Precision, F1, LogLoss, AUC, Brier and ECE

**References:**

``[1] Navas-Palencia, G. (2020). Optimal binning: Mathematical programming formulation. arXiv:2001.08025.``

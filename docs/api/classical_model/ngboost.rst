====================================
NGBoost
====================================

NGBoost classical method implementation.

NGBoost fits the parameters of a predictive distribution with natural gradient boosting: a normal distribution for regression and a categorical distribution for classification. The validation partition drives early stopping. TALENT returns the predicted mean or the class probabilities.

.. automodule:: TALENT.model.classical_methods.ngboost
   :members:
   :undoc-members:
   :show-inheritance:

.. class:: NGBoostMethod
   :noindex:

   NGBoost method for classification and regression tasks.
   
   **Key Features:**
   
   - Uses NGBClassifier for classification and NGBRegressor for regression
   - Inherits from the XGBoostMethod class
   - Supports binary and multiclass classification
   - Uses the implementation of the optional `ngboost` package
   - Shares its preprocessing with Random Forest
   - Saves the trained model to a pickle file for later use

   .. method:: __init__(args, is_regression)
      :noindex:
      
      Initialize the NGBoost method.
      
      **Parameters:**
      
      * **args** (*object*) -- Configuration arguments containing model settings
      * **is_regression** (*bool*) -- Whether the task is regression (True) or classification (False)

   .. method:: construct_model(model_config=None)
      :noindex:
      
      Construct the NGBoost model instance.
      
      **Parameters:**
      
      * **model_config** (*dict, optional*) -- Model configuration parameters for NGBoost
      
      **Model Creation:**
      
      - For classification: creates `NGBClassifier`
      - For regression: creates `NGBRegressor`

   .. method:: fit(data, info, train=True, config=None)
      :noindex:
      
      Train the NGBoost model on the provided data.
      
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
      
      Make predictions using the trained NGBoost model.
      
      **Parameters:**
      
      * **data** (*tuple*) -- Tuple containing (N, C, y) where N is numerical features, C is categorical features, y is labels
      * **info** (*dict*) -- Dataset information
      * **model_name** (*str*) -- Name of the model for saving/loading
      
      **Returns:**
      
      A tuple ``(metric_values, metric_names, predictions)``. The predictions contain class probabilities or regression values in the original target units.
      
      **Prediction Process:**
      
      1. **Data Preprocessing:** Applies same preprocessing as training data
      2. **Model Loading:** Loads the trained NGBoost model
      3. **Prediction:** Generates predictions using the fitted model
      4. **Output:** Returns probabilities for classification or values for regression

**Evaluation Metrics:**

- **For regression:** returns MAE, R2, RMSE metrics
- **For classification:** returns Accuracy, Avg_Recall, Avg_Precision, F1, LogLoss, AUC, Brier and ECE

**References:**

``[1] Duan, T., Avati, A., Ding, D. Y., Thai, K. K., Basu, S., Ng, A., & Schuler, A. (2020). NGBoost: Natural gradient boosting for probabilistic prediction. ICML 2020.``

====================================
EBM
====================================

EBM classical method implementation.

The Explainable Boosting Machine learns one shape function per feature and per selected feature pair with cyclic boosting. The prediction is the sum of these terms, so each contribution can be plotted and inspected.

.. automodule:: TALENT.model.classical_methods.ebm
   :members:
   :undoc-members:
   :show-inheritance:

.. class:: EBMMethod
   :noindex:

   EBM method for classification and regression tasks.
   
   **Key Features:**
   
   - Uses ExplainableBoostingClassifier for classification and ExplainableBoostingRegressor for regression
   - Inherits from the NativeCategoricalMethod class
   - Supports binary and multiclass classification
   - Requires ``pip install "interpret>=0.7"``
   - Passes categorical features to the backend as nominal features
   - Saves the trained model to a pickle file for later use

   .. method:: __init__(args, is_regression)
      :noindex:
      
      Initialize the EBM method.
      
      **Parameters:**
      
      * **args** (*object*) -- Configuration arguments containing model settings
      * **is_regression** (*bool*) -- Whether the task is regression (True) or classification (False)

   .. method:: construct_model(model_config=None)
      :noindex:
      
      Construct the EBM model instance.
      
      **Parameters:**
      
      * **model_config** (*dict, optional*) -- Model configuration parameters for EBM
      
      **Model Creation:**
      
      - For classification: creates `ExplainableBoostingClassifier`
      - For regression: creates `ExplainableBoostingRegressor`

   .. method:: fit(data, info, train=True, config=None)
      :noindex:
      
      Train the EBM model on the provided data.
      
      **Parameters:**
      
      * **data** (*tuple*) -- Tuple containing (N, C, y) where N is numerical features, C is categorical features, y is labels
      * **info** (*dict*) -- Dataset information
      * **train** (*bool, default=True*) -- Whether to train the model or just load from checkpoint
      * **config** (*dict, optional*) -- Additional configuration parameters
      
      **Returns:**
      
      * **time_cost** (*float*) -- Training time in seconds
      
      **Training Process:**
      
      1. **Data Preprocessing:** Handles missing values and builds a DataFrame with string categories
      2. **Model Training:** Fits the model to the training partition. Every outer bag holds out part of it for early stopping, so the validation partition is only used to score tuning trials
      3. **Model Saving:** Saves the trained model to disk for later use

   .. method:: predict(data, info, model_name)
      :noindex:
      
      Make predictions using the trained EBM model.
      
      **Parameters:**
      
      * **data** (*tuple*) -- Tuple containing (N, C, y) where N is numerical features, C is categorical features, y is labels
      * **info** (*dict*) -- Dataset information
      * **model_name** (*str*) -- Name of the model for saving/loading
      
      **Returns:**
      
      A tuple ``(metric_values, metric_names, predictions)``. The predictions contain class probabilities or regression values in the original target units.
      
      **Prediction Process:**
      
      1. **Data Preprocessing:** Applies same preprocessing as training data
      2. **Model Loading:** Loads the trained EBM model
      3. **Prediction:** Generates predictions using the fitted model
      4. **Output:** Returns probabilities for classification or values for regression

**Evaluation Metrics:**

- **For regression:** returns MAE, R2, RMSE metrics
- **For classification:** returns Accuracy, Avg_Recall, Avg_Precision, F1, LogLoss, AUC, Brier and ECE

**References:**

``[1] Lou, Y., Caruana, R., Gehrke, J., & Hooker, G. (2013). Accurate intelligible models with pairwise interactions. KDD, 623-631.``

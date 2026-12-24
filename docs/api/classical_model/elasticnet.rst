====================================
Elastic Net
====================================

Elastic Net classical method implementation.

Elastic Net is linear regression with an L1 and an L2 penalty. Set `l1_ratio` to 0 for ridge and to 1 for lasso.

.. automodule:: TALENT.model.classical_methods.elasticnet
   :members:
   :undoc-members:
   :show-inheritance:

.. class:: ElasticNetMethod
   :noindex:

   Elastic Net method for regression tasks.
   
   **Key Features:**
   
   - Uses scikit-learn's ElasticNet
   - Supports regression only
   - Inherits from the KnnMethod class
   - Shares its preprocessing with Random Forest
   - Saves the trained model to a pickle file for later use

   .. method:: __init__(args, is_regression)
      :noindex:
      
      Initialize the Elastic Net method.
      
      **Parameters:**
      
      * **args** (*object*) -- Configuration arguments containing model settings
      * **is_regression** (*bool*) -- Must be True, because the method supports regression only

   .. method:: construct_model(model_config=None)
      :noindex:
      
      Construct the Elastic Net model instance.
      
      **Parameters:**
      
      * **model_config** (*dict, optional*) -- Model configuration parameters for Elastic Net
      
      **Model Creation:**
      
      - Creates `ElasticNet`

   .. method:: fit(data, info, train=True, config=None)
      :noindex:
      
      Train the Elastic Net model on the provided data.
      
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
      
      Make predictions using the trained Elastic Net model.
      
      **Parameters:**
      
      * **data** (*tuple*) -- Tuple containing (N, C, y) where N is numerical features, C is categorical features, y is labels
      * **info** (*dict*) -- Dataset information
      * **model_name** (*str*) -- Name of the model for saving/loading
      
      **Returns:**
      
      A tuple ``(metric_values, metric_names, predictions)``. The predictions contain regression values in the original target units.
      
      **Prediction Process:**
      
      1. **Data Preprocessing:** Applies same preprocessing as training data
      2. **Model Loading:** Loads the trained Elastic Net model
      3. **Prediction:** Generates predictions using the fitted model
      4. **Output:** Returns values in the original target units

**Evaluation Metrics:**

- **For regression:** returns MAE, R2, RMSE metrics

**References:**

``[1] Zou, H., & Hastie, T. (2005). Regularization and variable selection via the elastic net. Journal of the Royal Statistical Society: Series B, 67(2), 301-320.``

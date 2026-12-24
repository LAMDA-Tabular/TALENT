====================================
LDA
====================================

LDA classical method implementation.

Linear discriminant analysis models every class as a Gaussian with a shared covariance matrix. The covariance estimate is shrunken to remain stable with many or correlated features.

.. automodule:: TALENT.model.classical_methods.lda
   :members:
   :undoc-members:
   :show-inheritance:

.. class:: LDAMethod
   :noindex:

   LDA method for classification tasks.
   
   **Key Features:**
   
   - Uses scikit-learn's LinearDiscriminantAnalysis
   - Supports classification only
   - Inherits from the KnnMethod class
   - Supports binary and multiclass classification
   - Shares its preprocessing with Random Forest
   - Saves the trained model to a pickle file for later use

   .. method:: __init__(args, is_regression)
      :noindex:
      
      Initialize the LDA method.
      
      **Parameters:**
      
      * **args** (*object*) -- Configuration arguments containing model settings
      * **is_regression** (*bool*) -- Must be False, because the method supports classification only

   .. method:: construct_model(model_config=None)
      :noindex:
      
      Construct the LDA model instance.
      
      **Parameters:**
      
      * **model_config** (*dict, optional*) -- Model configuration parameters for LDA
      
      **Model Creation:**
      
      - Creates `LinearDiscriminantAnalysis`

   .. method:: fit(data, info, train=True, config=None)
      :noindex:
      
      Train the LDA model on the provided data.
      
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
      
      Make predictions using the trained LDA model.
      
      **Parameters:**
      
      * **data** (*tuple*) -- Tuple containing (N, C, y) where N is numerical features, C is categorical features, y is labels
      * **info** (*dict*) -- Dataset information
      * **model_name** (*str*) -- Name of the model for saving/loading
      
      **Returns:**
      
      A tuple ``(metric_values, metric_names, predictions)``. The predictions contain class probabilities.
      
      **Prediction Process:**
      
      1. **Data Preprocessing:** Applies same preprocessing as training data
      2. **Model Loading:** Loads the trained LDA model
      3. **Prediction:** Generates predictions using the fitted model
      4. **Output:** Returns class probabilities

**Evaluation Metrics:**

- **For classification:** returns Accuracy, Avg_Recall, Avg_Precision, F1, LogLoss, AUC, Brier and ECE

**References:**

``[1] Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems. Annals of Eugenics, 7(2), 179-188.``

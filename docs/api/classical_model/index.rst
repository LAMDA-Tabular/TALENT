Classical Methods
=================

Overview
--------

The classical methods module provides implementations of traditional machine learning algorithms for tabular data analysis. All methods inherit from the base `classical_methods` class and provide a unified interface for training, prediction, and evaluation.

Available Methods
-----------------

**Classification and Regression Methods:**
- Support Vector Machine (SVM)
- XGBoost
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest
- Extra Trees
- LightGBM
- CatBoost
- AdaBoost
- HistGradientBoosting
- NGBoost
- ChimeraBoost
- EBM
- APLR
- FIGS
- Scorecard (no multiclass support)

**Classification Only Methods:**
- Logistic Regression
- Linear Discriminant Analysis (LDA)
- Naive Bayes
- Nearest Centroid Method (NCM)

**Regression Only Methods:**
- Linear Regression
- Elastic Net

**Baseline Methods:**
- Dummy Classifier/Regressor

Common Features
---------------

All classical methods in TALENT share the following features:

- Automatic data preprocessing (missing value handling, encoding, normalization)
- Unified evaluation metrics
- Model persistence (save/load functionality)
- Support for both numerical and categorical features
- Configurable hyperparameters
- Training time measurement

Usage Example
-------------

.. code-block:: python

    from TALENT.model.classical_methods.svm import SvmMethod
    
    # Initialize the model
    svm = SvmMethod(args, is_regression=False)
    
    # Train the model
    time_cost = svm.fit(data, info, train=True)
    
    # Make predictions
    vres, metric_name, predictions = svm.predict(test_data, info, 'best-val')
    
This section contains documentation for all classical machine learning methods implemented in TALENT.

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   base
   svm
   xgboost
   knn
   rfm
   xrfm
   logreg
   catboost
   adaboost
   histgradientboosting
   ngboost
   chimeraboost
   ebm
   aplr
   figs
   scorecard
   decisiontree
   randomforest
   extratrees
   lightgbm
   naivebayes
   ncm
   dummy
   lr
   elasticnet
   lda


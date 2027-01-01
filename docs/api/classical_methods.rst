====================================
Classical Methods
====================================

Overview
--------

The classical methods module provides implementations of traditional machine learning algorithms for tabular data analysis. All methods inherit from the base `classical_methods` class and provide a unified interface for training, prediction, and evaluation.


Available Methods
-----------------

**Base Components:**

- :doc:`Base <classical_model/base>`: Base class for all classical machine learning methods, providing common interface and utilities

**Tree-Based Methods:**

- :doc:`Decision Tree <classical_model/decisiontree>`: Single classification or regression tree
- :doc:`Random Forest <classical_model/randomforest>`: Ensemble learning method using multiple decision trees
- :doc:`Extra Trees <classical_model/extratrees>`: Ensemble of trees with randomly drawn split thresholds
- :doc:`XGBoost <classical_model/xgboost>`: Gradient boosting framework with optimized implementation
- :doc:`LightGBM <classical_model/lightgbm>`: Light gradient boosting machine with high efficiency
- :doc:`CatBoost <classical_model/catboost>`: Gradient boosting with categorical features support
- :doc:`AdaBoost <classical_model/adaboost>`: Boosting that reweights the training rows
- :doc:`HistGradientBoosting <classical_model/histgradientboosting>`: scikit-learn's histogram-based gradient boosting
- :doc:`NGBoost <classical_model/ngboost>`: Natural gradient boosting of a full predictive distribution
- :doc:`ChimeraBoost <classical_model/chimeraboost>`: Gradient boosting with oblivious trees and ordered target statistics

**Glass-Box Methods:**

- :doc:`EBM <classical_model/ebm>`: Explainable Boosting Machine with pairwise interactions
- :doc:`APLR <classical_model/aplr>`: Boosted sum of piecewise linear terms
- :doc:`FIGS <classical_model/figs>`: Sum of a few shallow trees
- :doc:`Scorecard <classical_model/scorecard>`: Linear model on optimally binned features, reported as points

**Linear Methods:**

- :doc:`Logistic Regression <classical_model/logreg>`: Linear model for classification tasks
- :doc:`Linear Regression <classical_model/lr>`: Linear model for regression tasks
- :doc:`Elastic Net <classical_model/elasticnet>`: Linear regression with L1 and L2 penalties
- :doc:`Linear Discriminant Analysis <classical_model/lda>`: Linear classifier with a shared covariance
- :doc:`Support Vector Machine <classical_model/svm>`: Calibrated linear classifier or linear support vector regressor

**Distance-Based Methods:**

- :doc:`K-Nearest Neighbors <classical_model/knn>`: Instance-based learning using nearest neighbors
- :doc:`Nearest Centroid Method <classical_model/ncm>`: Classification based on centroid distances

**Kernel Methods:**

- :doc:`RFM <classical_model/rfm>` learns a feature metric for kernel prediction.
- :doc:`xRFM <classical_model/xrfm>` fits local feature metrics using an adaptive tree.

**Probabilistic Methods:**

- :doc:`Naive Bayes <classical_model/naivebayes>`: Probabilistic classifier based on Bayes theorem

**Utility Methods:**

- :doc:`Dummy Baseline <classical_model/dummy>`: Baseline classifier or regressor

.. toctree::
   :maxdepth: 2
   :caption: Classical Methods:

   classical_model/index



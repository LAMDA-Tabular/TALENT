====================================
Methods in TALENT
====================================

Choosing a method
=================

Use the method ID as the first argument to ``TALENT.run`` or the value of
``--model_type``. The tables below come from ``TALENT.list_methods()`` at
build time. HPO indicates whether TALENT accepts ``tune=True``. Training rows
shows the default training budget. A dash means the registry sets no cap.
Backends can impose their own limits. See :doc:`api/core` for sampling,
:doc:`api/foundation_models` for configuration and :doc:`dependencies`
for installation.

.. talent-registry

==========================
Deep learning references
==========================

TALENT offers the following deep learning models, specifically designed to enhance performance on tabular data:

1. `MLP <https://arxiv.org/abs/2106.11959>`_ : A multi-layer neural network implemented according to RTDL.
2. `ResNet <https://arxiv.org/abs/2106.11959>`_ : A DNN that uses skip connections across many layers.
3. `SNN <https://arxiv.org/abs/1706.02515>`_ : A self-normalizing network that uses the SELU activation, enabling deeper network training.
4. `DANets <https://arxiv.org/abs/2112.02962>`_ : Groups correlated features to enhance tabular data processing while reducing computational complexity.
5. `TabCaps <https://openreview.net/pdf?id=OgbtSLESnI>`_ : A capsule network that encapsulates feature values into vectorial representations.
6. `DCNv2 <https://arxiv.org/abs/2008.13535>`_ (``dcn2``): Combines an MLP module with a feature crossing module using linear layers and multiplications.
7. `NODE <https://arxiv.org/abs/1909.06312>`_: Generalizes oblivious decision trees, blending gradient-based optimization and hierarchical representation learning.
8. `GrowNet <https://arxiv.org/abs/2002.07971>`_ : A gradient boosting method using shallow neural networks. Classification uses a row-wise second-order cross-entropy objective for binary and multiclass tasks. The corrective step jointly updates the ensemble. Scores from earlier releases can differ.
9. `TabNet <https://arxiv.org/abs/1908.07442>`_ : Sequential attention-based method for tabular data, enhancing feature selection and providing interpretability.
10. `TabR <https://arxiv.org/abs/2307.14338>`_ : A model integrating KNN and attention mechanisms to improve prediction accuracy.
11. `ModernNCA <https://arxiv.org/abs/2407.03257>`_ : Inspired by traditional NCA, this model makes predictions using relationships with neighbors in a learned embedding space.
12. `DNNR <https://arxiv.org/abs/2205.08434>`_ : Enhances KNN using local gradients and Taylor approximations for better predictions.
13. `AutoInt <https://arxiv.org/abs/1810.11921>`_ : Uses multi-head self-attention to automatically learn high-order feature interactions.
14. `Saint <https://arxiv.org/abs/2106.01342>`_ : A token-based model that applies row and column attention mechanisms to tabular data.
15. `TabTransformer <https://arxiv.org/abs/2012.06678>`_ : Enhances tabular data modeling by transforming categorical features into contextual embeddings.
16. `FT-Transformer <https://arxiv.org/abs/2106.11959>`_ (``ftt``): A feature transformation-based method using attention mechanisms on tabular data.
17. `TANGOS <https://openreview.net/pdf?id=n6H86gW8u0d>`_ : A regularization-based method encouraging neuron specialization for tabular data.
18. `SwitchTab <https://arxiv.org/abs/2401.02013>`_ : A self-supervised method improving representation learning through an encoder-decoder framework.
19. `PTaRL <https://openreview.net/pdf?id=G32oY4Vnm8>`_ : Enhances prediction by constructing a prototype-based space for regularization.
20. `TabPFN <https://arxiv.org/abs/2207.01848>`_ : A pre-trained model that generalizes across diverse tabular tasks.
21. `HyperFast <https://arxiv.org/abs/2402.14335>`_ : A meta-trained hypernetwork that generates task-specific neural networks for tabular data.
22. `TabPTM <https://arxiv.org/abs/2311.00055>`_ : Standardizes heterogeneous datasets using meta-representations for tabular data.
23. `BiSHop <https://arxiv.org/abs/2404.03830>`_ : A sparse Hopfield model for tabular learning with column-wise and row-wise modules.
24. `ProtoGate <https://arxiv.org/abs/2306.12330>`_ : A prototype-based model for feature selection in HDLSS biomedical data.
25. `RealMLP <https://arxiv.org/abs/2407.04491>`_ : An improved multilayer perceptron (MLP) with better efficiency.
26. `MLP_PLR <https://arxiv.org/abs/2203.05556>`_ : An enhanced MLP that uses periodic activations to improve performance.
27. `Excelformer <https://arxiv.org/abs/2301.02819>`_ : A model featuring semi-permeable attention modules for tabular data, addressing rotational invariance.
28. `GRANDE <https://arxiv.org/abs/2309.17130>`_ : A tree-mimic model using gradient descent for axis-aligned decision trees.
29. `AMFormer <https://arxiv.org/abs/2402.02334>`_ : A transformer-based method for tabular data, with attention mechanisms based on feature interactions.
30. `Trompt <https://arxiv.org/abs/2305.18446>`_ : A prompt-based neural network for separating intrinsic column features and sample-specific feature importance.
31. `TabM <https://arxiv.org/abs/2410.24210>`__ :  A model based on MLP and variations of BatchEnsemble.
32. `TabPFN v2 <https://doi.org/10.1038/s41586-024-08328-6>`__: A general model which involves the use of pre-trained deep neural networks that can be directly applied to any tabular task.
33. `T2Gformer <https://arxiv.org/abs/2211.16887>`__: A Transformer network for tabular learning that processes data guided by relation graphs and uses a Cross-level Readout for global semantics in prediction.
34. `TabICL <https://arxiv.org/abs/2502.05564>`__: A comparable tabular foundation model with performance on par with TabPFN v2.
35. `TabAutoPNPNet <https://www.mdpi.com/2079-9292/14/6/1165>`__: A tabular model based on periodicity, particularly the Fourier transform and Chebyshev polynomials, with performance on par with or superior to FT-Transformer.
36. `Mitra <https://www.amazon.science/blog/mitra-mixed-synthetic-priors-for-enhancing-tabular-foundation-models>`__: A tabular foundation model learned with mixed synthetic priors.
37. `LimiX <https://arxiv.org/abs/2509.03505>`__: A tabular foundation model that leverages transformers to support a wide range of tasks, from prediction to imputation and causal inference, within a unified architecture.
38. `Real-TabPFN <https://arxiv.org/abs/2507.03971>`__ (``tabpfn_real``): An enhanced tabular foundation model that extends TabPFNv2 through continued pre-training on real-world datasets for classification tasks.
39. `TabPFN v3 <https://github.com/PriorLabs/TabPFN>`__: TabPFN v3 (PriorLabs 2026), with native context up to ~1M rows × 200 features. Requires ``pip install -U 'tabpfn>=8.0.0'``.
40. `TabICL v2 <https://github.com/soda-inria/tabicl>`__: TabICL v2 (ICML 2026), supporting both classification and regression. Requires ``pip install -U 'tabicl>=2.0.0'``.
41. `TabPFN v2.5 <https://arxiv.org/abs/2511.08667>`__: TabPFN v2.5 (PriorLabs, Nov 2025), the intermediate release between v2 and v3, with a default training-row budget of 100,000. Requires ``pip install -U 'tabpfn>=8.0.0'``.
42. `TabDPT <https://github.com/layer6ai-labs/TabDPT-inference>`__: A tabular foundation model from Layer 6 AI that combines in-context learning with retrieval and self-supervised pre-training on real data. Requires ``pip install -U tabdpt``.
43. `TabFM <https://github.com/google-research/tabfm>`__: Google's zero-shot tabular foundation model for classification (up to 10 classes) and regression. Requires ``pip install -U "tabfm[pytorch]"``; the model weights use the TabFM Non-Commercial License.
44. `TRC <https://arxiv.org/abs/2603.16569>`__: A post-hoc Tabular Representation Corrector (TPAMI 2026) that freezes a trained FT-Transformer backbone, learns to remove representation shift, and maps corrected representations into a compact light-embedding space.
45. `TabPFN-3.5 <https://github.com/PriorLabs/TabPFN>`__: The successor of TabPFN-3 (PriorLabs, Sep 2026) with published maxima of 1M training rows and 20k features. Requires ``pip install -U 'tabpfn>=9.0.0'``; the weights use a non-commercial license.
46. `Kumo Tabular <https://github.com/NVIDIA/structured-data-models>`__: NVIDIA's tabular foundation model (Sep 2026, small / medium / large) under the commercially usable OpenMDW-1.1 license. Requires Python >= 3.11 and ``pip install git+https://github.com/NVIDIA/structured-data-models.git``.
47. `Mitra-v2 <https://arxiv.org/abs/2609.04540>`__: The second-generation Mitra (AutoGluon, Sep 2026) for classification and regression (1000-bin distributional head), run zero-shot.
48. `Causilo <https://github.com/nums-ai/causilo>`__: A tabular foundation model from Nums AI (Sep 2026). Requires ``pip install -U causilo`` (PyTorch >= 2.13); the weights use the non-commercial Causilo License. Use ``causilo_v1_0`` or ``causilo_v1_5`` to select an explicit version.
49. `Xiaomi-TabLDM <https://github.com/xiaomi-research/xiaomi-tabldm>`__: Xiaomi's tabular foundation model (Sep 2026). Requires ``pip install git+https://github.com/xiaomi-research/xiaomi-tabldm.git``.
50. `EXAONE-Tabular <https://github.com/LGAI-Research/EXAONE-Tabular>`__: LG AI Research's tabular foundation model (2026), weights for research and education only. Requires Python >= 3.11 and ``pip install "exaonetabular @ git+https://github.com/LGAI-Research/EXAONE-Tabular.git"``.
51. `LimiX-2 <https://github.com/limix-ldm-ai/LimiX>`__: The 400M-parameter successor of LimiX (StableAI, Sep 2026) for classification (2-10 classes) and regression; weights under the StableAI LimiX Non-Commercial License. Requires Python >= 3.12 and ``pip install git+https://github.com/limix-ldm-ai/LimiX.git``.
52. `Lattice <https://github.com/hachure-ai/Lattice>`__: Pretrained in-context classification and regression on CPU or CUDA. Use ``lattice`` for the ~38M model and ``lattice_tiny`` for the ~10M model. Both default to eight ensemble members.
53. `TabAbax <https://arxiv.org/abs/2611.00562>`__: A pretrained tabular foundation model for local classification and regression. Use ``tababax`` with the optional TabAbax backend and task-specific checkpoints.
54. `TabPOINT <https://github.com/rgklab/tabpoint>`__: An in-context model from the University of Toronto with one checkpoint for classification and regression. Use ``tabpoint`` after requesting access to the gated weights.
55. `LightPFN 2 <https://github.com/GioOtto/LightPFN>`__: A compact in-context model for classification and regression, designed for large training tables. Use ``lightpfn``.
56. `TabPFN-2.6 <https://huggingface.co/Prior-Labs/tabpfn_2_6>`__: TabPFN v2.6 (PriorLabs, 2026), the release between v2.5 and v3. Use ``tabpfn_v2_6``. Requires ``pip install -U 'tabpfn>=8.0.0'``.
57. `TabSil 1.5 <https://github.com/Aiden-Jeon/tabsil>`__: An in-context model with one checkpoint for classification (up to 160 classes) and regression. Use ``tabsil``.
58. `TabH2O <https://huggingface.co/h2oai/tabh2o-v1.1>`__: H2O.ai's tabular foundation model, with one checkpoint for classification and regression. Use ``tabh2o``.
59. `RefineICL-2 <https://huggingface.co/inclusionAI/LingSante-Pulse-RefineICL-2>`__: An in-context model for classification and regression with an optional thinking stage. Use ``refineicl_v2``.
60. `FirePFN <https://arxiv.org/abs/2612.05628>`__: An in-context classifier with kernels written in Triton. Use ``firepfn`` on a CUDA GPU.
61. `FTFM <https://github.com/machinelearningnuremberg/ftfm-official>`__: A tabular foundation model for classification. Use ``ftfm``.
62. `TabDPT-Turbo <https://openreview.net/pdf?id=Y00pwFyrHR>`__: The 1.2 release of TabDPT, which shares one subsampled context across all queries. Use ``tabdpt_turbo``.
63. `TabSwift <https://github.com/LAMDA-Tabular/TabSwift>`__: A tabular foundation model from LAMDA (ICML 2026) with one checkpoint for classification and regression. The code is bundled. Install ``psutil`` and, for checkpoint downloads, ``huggingface_hub``. Use ``tabswift``.
64. `iLTM <https://arxiv.org/abs/2511.15941>`__: A pretrained hypernetwork combined with tree embeddings and retrieval, fine-tuned on each dataset. Use ``iltm``.
65. `TabPack <https://arxiv.org/abs/2607.05380>`__: Trains many MLPs with sampled hyperparameters in parallel and combines them in a greedy ensemble. Use ``tabpack``. Requires ``pip install "tabpackage[sklearn]==0.0.2.dev0"``.

Release-specific method IDs include ``limix_v2_1016``, ``tabdpt_turbo`` and ``tabdpt_v1_3``.
For Inpriora, Seldon, Seldon-mini, TabAbax, TabPOINT and LightPFN 2 use ``inpriora``,
``seldon``, ``seldon_mini``, ``tababax``, ``tabpoint`` and ``lightpfn``. These methods support classification and regression. See
:doc:`dependencies` for the corresponding packages and weight access.

==========================
Classical references
==========================

TALENT integrates the following classical machine learning methods, which serve as strong baselines for tabular data tasks:

1. **CatBoost**: A gradient boosting algorithm that excels at handling categorical features and performing well on tabular datasets.
2. **Dummy baseline**: By default, returns the training class proportions for classification or the training target mean for regression.
3. **K-Nearest Neighbors (KNN)**: A classic instance-based learning algorithm that makes predictions based on the closest training samples.
4. **LightGBM**: A highly efficient gradient boosting framework that uses decision tree algorithms to reduce memory usage and improve speed.
5. **Logistic Regression (LogReg)**: A linear classifier that estimates class probabilities for binary or multiclass outcomes.
6. **Linear Regression** (``LinearRegression``): A regression method that models the relationship between a dependent variable and one or more independent variables.
7. **Naive Bayes**: A Gaussian classifier that assumes the features are conditionally independent given the class.
8. **Nearest Class Mean (NCM)**: A classifier that assigns a sample to the class whose mean is closest to the sample, based on a distance metric.
9. **Random Forest**: An ensemble learning method that constructs multiple decision trees and merges them to improve the accuracy and robustness of predictions.
10. **Support Vector Machine (SVM)**: Use ``svm`` for a linear classifier with three-fold sigmoid calibration or a linear support vector regressor.
11. **XGBoost**: An advanced gradient boosting algorithm that is particularly effective for structured/tabular data and provides robust performance in competition settings.
12. `RFM <https://www.science.org/doi/10.1126/science.adi5639>`_: A non-deep, backpropagation-free feature learning algorithm that iteratively applies AGOP to a kernel machine to adaptively learn task-specific features.
13. `xRFM <https://arxiv.org/abs/2508.10053>`_: Combines RFMs with an adaptive tree structure, enabling it to learn features local to data subsets and scale log-linearly with the number of samples.
14. `Extra Trees <https://doi.org/10.1007/s10994-006-6226-1>`__: An ensemble of trees grown with randomly drawn split thresholds. Use ``ExtraTrees``.
15. `EBM <https://github.com/interpretml/interpret>`__: The Explainable Boosting Machine, an additive glass-box model with pairwise interactions. Use ``ebm``. Requires ``pip install "interpret>=0.7"``.
16. `APLR <https://github.com/ottenbreit-data-science/aplr>`__: Automatic Piecewise Linear Regression, a boosted sum of piecewise linear terms that stays interpretable at low interaction levels. Use ``aplr``. Requires ``pip install "aplr>=10.26.0"``.
17. `ChimeraBoost <https://github.com/bbstats/chimeraboost>`__: Gradient boosting with oblivious trees and ordered target statistics for categorical features. Use ``chimeraboost``. Requires ``pip install "chimeraboost>=0.30.0"``.
18. `Decision Tree <https://scikit-learn.org/stable/modules/tree.html>`__: A single classification or regression tree. Small trees can be read as a set of rules. Use ``DecisionTree``.
19. `Elastic Net <https://doi.org/10.1111/j.1467-9868.2005.00503.x>`__: Linear regression with L1 and L2 penalties, including ridge and lasso as special cases. Regression only. Use ``ElasticNet``.
20. `LDA <https://doi.org/10.1111/j.1469-1809.1936.tb02137.x>`__: Linear discriminant analysis with a shrunken covariance estimate. Classification only. Use ``LDA``.
21. `AdaBoost <https://doi.org/10.1006/jcss.1997.1504>`__: Boosting that reweights the training rows after every weak learner. Use ``AdaBoost``.
22. `HistGradientBoosting <https://scikit-learn.org/stable/modules/ensemble.html#histogram-based-gradient-boosting>`__: scikit-learn's histogram-based gradient boosting. Use ``HistGradientBoosting``.
23. `FIGS <https://arxiv.org/abs/2201.11931>`__: Fast Interpretable Greedy-Tree Sums, a sum of a few shallow trees with a limited total number of rules. Use ``figs``. Requires ``pip install "imodels>=3.0.4"``.
24. `Scorecard <https://github.com/guillermo-navas-palencia/optbinning>`__: Uses logistic regression on weight-of-evidence bins for binary classification and ridge regression on bin means for regression. Binary classification and regression only. Use ``scorecard``. Requires ``pip install "optbinning>=1.1.0"`` (Python 3.11+).
25. `NGBoost <https://arxiv.org/abs/1910.03225>`__: Natural gradient boosting that predicts a full distribution. Use ``ngboost``. Requires ``pip install "ngboost>=0.7.1"``.

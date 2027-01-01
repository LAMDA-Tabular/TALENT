**HyperFast**
=============

A meta-trained hypernetwork that generates task-specific neural networks for instant classification of tabular data.


Functions
~~~~~~~~~

.. code-block:: python

    class HyperFast(nn.Module)

HyperFast model using hypernetworks for dynamic weight generation.

**Parameters:**

* **cfg** - Configuration object containing:
  - **n_dims** *(int)* - Number of dimensions.
  - **max_categories** *(int)* - Maximum number of categories.
  - **rf_size** *(int)* - Random feature size.
  - **torch_pca** *(bool)* - Whether to use torch PCA.
  - **clip_data_value** *(float)* - Data clipping value.
  - **hn_n_layers** *(int)* - Number of hypernetwork layers.
  - **hn_hidden_size** *(int)* - Hypernetwork hidden size.
  - **main_n_layers** *(int)* - Number of main network layers.

**Input:**

* **X** *(Tensor)* - Input features.
* **y** *(Tensor)* - Target labels.
* **n_classes** *(int)* - Number of classes.

**Output:**

* A tuple containing the random feature transform, fitted PCA and generated main network.


.. code-block:: python

    class TorchPCA

PyTorch implementation of PCA for dimensionality reduction.

**Parameters:**

* **n_components** *(int)* - Number of components to keep.

**Methods:**

* **fit_transform(self, X)** - Fit PCA and transform data.
* **transform(self, X)** - Transform data using fitted PCA.


.. code-block:: python

    def forward_main_network(x, main_network)

Apply the generated weights and biases to the transformed inputs. Returns
the network output and the intermediate activations. The HyperFast forward
pass constructs random features and computes class statistics internally.

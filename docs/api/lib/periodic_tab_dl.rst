**Periodic Tab DL**
===================

Periodic Tab DL provides Fourier-based feature encoding and periodic neural networks for tabular data processing.


Functions
~~~~~~~~~

.. code-block:: python

    class FourierEncoder(nn.Module)

Fourier Feature Encoder Layer with optional Random Fourier Features (RFF).

**Parameters:**

* **input_size** *(int)* - Number of input features.
* **num_features_per_input** *(int)* - Number of Fourier features per input feature.
* **kernel_size** *(int, optional, Default is 1)* - Size of the kernel for local feature extraction.
* **scale_input** *(bool, optional, Default is True)* - Whether to scale the input with learnable parameters.
* **init_frequency_range** *(tuple, optional, Default is (0.0, 5.0))* - Range for frequency initialization.
* **use_feature_scaling** *(bool, optional, Default is True)* - Whether to add learnable scaling for Fourier features.
* **use_convolution** *(bool, optional, Default is True)* - Whether to apply convolution over input features.
* **activation** *(str, optional, Default is 'sin_cos')* - Activation function ('sin_cos', 'sin', 'cos', 'tanh').
* **frequency_init** *(str, optional, Default is 'log')* - Method for initializing frequencies.
* **frequency_scale** *(float, optional, Default is None)* - Scaling factor for frequencies.
* **use_phase_shift** *(bool, optional, Default is True)* - Whether to use learnable phase shifts.
* **use_learnable_amplitude** *(bool, optional, Default is True)* - Whether to use learnable amplitude scaling.
* **use_rff** *(bool, optional, Default is True)* - Whether to use Random Fourier Features.
* **rff_sigma** *(float, optional, Default is 1.0)* - Bandwidth parameter for RFF.

**Input:**

* **x** *(Tensor)* - Input tensor of shape (batch_size, input_size).

**Output:**

* **Tensor** - Fourier encoded features.


.. code-block:: python

    class FourierBlock(nn.Module)

Fourier block for periodic neural networks.

**Parameters:**

* **input_dim** *(int)* - Input dimension.
* **hidden_dim** *(int)* - Hidden dimension.
* **output_dim** *(int)* - Output dimension.
* **activation** *(str, optional, Default is 'relu')* - Activation function.

**Input:**

* **x** *(Tensor)* - Input tensor.

**Output:**

* **Tensor** - Block output.


.. code-block:: python

    class FourierNet(nn.Module)

Fourier-based neural network for tabular data.

**Parameters:**

* **input_dim** *(int)* - Input dimension.
* **hidden_dims** *(List[int])* - List of hidden dimensions.
* **output_dim** *(int)* - Output dimension.
* **activation** *(str, optional, Default is 'relu')* - Activation function.

**Input:**

* **x** *(Tensor)* - Input tensor.

**Output:**

* **Tensor** - Network output.


.. code-block:: python

    class TabFourierNet(nn.Module)

Tabular Fourier network with feature encoding.

**Parameters:**

* **input_dim** *(int)* - Input dimension.
* **hidden_dims** *(List[int])* - List of hidden dimensions.
* **output_dim** *(int)* - Output dimension.
* **fourier_params** *(Dict)* - Fourier encoder parameters.

**Input:**

* **x** *(Tensor)* - Input tensor.

**Output:**

* **Tensor** - Network output.


.. code-block:: python

    class AutoPNPEncoder(nn.Module)

Combines Fourier features with polynomial terms for continuous inputs.
The encoder takes ``input_size``, ``num_fourier_features`` and
``max_poly_terms``. The default polynomial family is Chebyshev.

.. code-block:: python

    class AutoPNPBlock(BaseBlock)

Stacks AutoPNP encoders with optional compression and dropout. Configure
the stack with ``num_layers``, ``compression_dim`` and ``dropout_prob``.

.. code-block:: python

    class TabAutoPNPNet(BaseTabNet)

The :ref:`tabautopnpnet adapter <method-tabautopnpnet>` constructs
``TALENT.model.models.tabautopnpnet.TabAutoPNPNet``. It combines the
continuous transformation with a separate categorical branch.

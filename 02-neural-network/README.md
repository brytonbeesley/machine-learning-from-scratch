# Lab 2 — Neural Networks from Scratch

In [Lab 1](../01-smallest-model/README.md), I fit a line to a noisy parabola and ended up with a nearly horizontal line. For this lab, I kept the same underlying relationship, $y = x^2 + \epsilon$, and gave the model only $x$ as input. I wanted to see how a neural network could learn the curvature without my supplying $x^2$ as a feature.

I trained a network with eight hidden neurons in NumPy and implemented backpropagation explicitly. The network achieved a **mean squared error of 0.077960 on held-out data**. I repeated the experiment twice, first removing the nonlinear activation and then restoring it but initializing every parameter to zero.

| Run | Hidden activation | Initial weights | Training MSE | Held-out MSE |
| --- | --- | --- | ---: | ---: |
| [Baseline](train.py) | tanh | Random | 0.069005 | 0.077960 |
| [Affine](train_linear.py) | Identity | Random | 7.163573 | 6.628719 |
| [Zero initialization](train_zero.py) | tanh | Zero | 7.210109 | 6.512087 |

![Network predictions fitted to noisy quadratic observations](images/Learned%20Model.png)

*The baseline network learned both sides of the parabola from a single input feature.*

## Training the network

I generated 800 inputs uniformly between −3 and 3 and added Gaussian noise with mean zero and standard deviation 0.25 to the squared inputs. I used seed 42, a learning rate of 0.03, and 5,000 epochs of full-batch gradient descent.

The scripts label the loss on the same 160 held-out examples as validation loss during training and testing MSE at the end. I use “held-out” here because there was only one split.

| Stage | NumPy expression | Shape |
| --- | --- | --- |
| Training inputs | `x_train` | (640, 1) |
| Hidden layer | `z1 = x_train @ W1 + b1` | (640, 8) |
| Hidden activations | `a1 = np.tanh(z1)` | (640, 8) |
| Predictions | `predictions = a1 @ W2 + b2` | (640, 1) |

Each hidden neuron has an input weight, a bias, and an output weight. The output layer adds one shared bias, for a total of $8 \times 3 + 1 = 25$ trainable parameters.

### Backpropagation

I used the chain rule to work backward from the mean squared error. The order of the matrix multiplications was easier to follow once I kept track of what each dimension represented.

```python
d_predictions = 2 * (predictions - y_train) / len(x_train)

dW2 = a1.T @ d_predictions
db2 = d_predictions.sum(axis=0, keepdims=True)

da1 = d_predictions @ W2.T
dz1 = da1 * (1 - a1**2)

dW1 = x_train.T @ dz1
db1 = dz1.sum(axis=0, keepdims=True)
```

For example, `a1.T` has shape (8, 640). Multiplying it by the (640, 1) prediction gradient gives one gradient for each of the eight output weights. The product `d_predictions @ W2.T` gives a (640, 8) array describing how each activation affected the loss.

I initially wondered why the bias gradient involved a sum when the loss was already a mean. The division by 640 is in `d_predictions`. Since the same output bias contributes to all 640 predictions, its gradient is the sum of those 640 contributions. Taking their mean would divide by 640 a second time.

![Training and validation MSE over 5,000 epochs](images/Training%20vs%20Validation%20Loss.png)

*Training MSE fell from 17.9721 to 0.1387 by epoch 500. Over the remaining 4,500 epochs it fell to 0.069005. For comparison, the expected MSE of the exact function $x^2$ on fresh noisy observations is the noise variance, $0.25^2 = 0.0625$.*

## How the eight neurons combine

I evaluated the network at 500 evenly spaced inputs. Each column of the resulting (500, 8) matrix contains one neuron’s activation across the input range.

![The eight learned tanh activations as functions of the input](images/Learned%20Hidden%20Neuron%20Activations.png)

*Each curve shows the output of one hidden neuron before the output layer applies its weight.*

The first neuron illustrates why I plotted the contributions separately. Its activation is bounded between −1 and 1, but its output weight is approximately −3.37. Multiplying by that weight reverses the sign and scales the activation.

![Individual hidden neuron activations multiplied by their output weights](images/Individual%20Neuron%20Contributions.png)

*At each input, the eight contributions sum to the prediction minus the output bias of 5.084176.*

I checked that interpretation by reconstructing all 500 predictions. The following calculation preserves a separate column for each neuron until the final sum.

```python
contributions = a1_plot * W2.T
reconstructed = contributions.sum(axis=1, keepdims=True) + b2
np.testing.assert_allclose(reconstructed, a1_plot @ W2 + b2, atol=1e-9)
```

The reconstruction passed for both the baseline and zero-initialized networks.

## Removing the nonlinear activation

In `train_linear.py`, I replaced $\tanh(z_1)$ with $z_1$. Substituting the first layer into the second shows why the network could only fit a line.

$$
\hat{y} = (xW_1 + b_1)W_2 + b_2 = x(W_1W_2) + (b_1W_2 + b_2)
$$

Using the learned parameters, the entire network reduces to $\hat{y} \approx -0.1218x + 3.1319$.

![Nearly horizontal line fitted to the quadratic data by the affine network](images/Affine%20Trained%20Model.png)

*All 25 parameters together specify a single effective slope and intercept for this input and output.*

![Hidden layer outputs in the affine experiment](images/Affine%20Learned%20Hidden%20Neuron%20Activations.png)

*With the identity activation, each hidden output is a line. Their weighted sum is also a line.*

![Training loss and logged validation loss for the affine experiment](images/Affine%20Model%20Training%20vs%20Validation%20Loss.png)

*Training MSE stabilized at 7.1636 by epoch 500. The validation curve needs a qualification.*

I initially removed `tanh` from training but left it in the plotting code. Correcting the plot revealed the expected line. The same discrepancy explains the remaining reconstruction failure and the two reported losses. Applying `tanh` to the learned hidden values reproduces the logged validation MSE of 8.1681. Using the affine model throughout gives **6.628719** on the same examples. That’s the value in the comparison table.

## Initializing every parameter to zero

In `train_zero.py`, I restored `tanh` and initialized both weight matrices and both biases to zero. The network learned a constant. Its output bias converged to **3.13836281**, the training targets’ mean to eight decimal places.

![Constant prediction at the mean training target](images/Trained%20Model%20%28Parameters%20Zeroed%29.png)

*The mean minimizes squared error when the model makes the same prediction for every input.*

![Training and validation loss with all parameters initialized to zero](images/Training%20vs%20Validation%20Loss%20%28Parameters%20Zeroed%29.png)

*Training MSE fell from 17.0594 to 7.2101 even though only one parameter changed.*

The backward pass explains why the remaining 24 parameters stayed at zero.

- With zero input weights and biases, every hidden activation is $\tanh(0) = 0$. Consequently, `a1.T @ d_predictions` gives a zero gradient for every output weight.
- With zero output weights, `d_predictions @ W2.T` sends a zero gradient back to the hidden layer. Its input weights and biases stay at zero on the next update.

![All eight hidden activations overlap at zero](images/Learned%20Hidden%20Neuron%20Activations%20%28Parameters%20Zeroed%29.png)

*The eight activation curves coincide because every hidden neuron returns zero for every input.*

![All eight weighted neuron contributions overlap at zero](images/Individual%20Neuron%20Contributions%20%28Parameters%20Zeroed%29.png)

*The reconstruction still passes. Summing eight zeros and adding the output bias recovers every prediction.*

The two experiments produced similar errors for different reasons. The affine network learned a slope and an intercept. The zero-initialized network retained the ability to represent a curve, but gradient descent could only adjust the intercept from that starting point.

## Reproduce the experiments

Run each script separately from this directory in a Python 3 environment with NumPy and Matplotlib installed.

```bash
python3 train.py
python3 train_linear.py
python3 train_zero.py
```

The affine script prints its metrics before the reconstruction assertion fails. To reproduce the affine prediction consistently, use the identity activation for training, validation, plotting, and reconstruction.

## Authorship and AI assistance

I worked through the forward and backward passes, ran the three experiments, and corrected the affine prediction plot. ChatGPT supplied starter code, helped me work through the gradient calculations and interpret the results, and drafted this README.

[Previous lab — Linear regression](../01-smallest-model/README.md) · [Curriculum](../README.md)

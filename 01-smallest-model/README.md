# Lab 1 — Linear Regression from Scratch

I started with a line because I could choose the slope and intercept myself, add noise to the observations, and see how closely gradient descent recovered the original parameters.

The line I used to generate the data was $y = 2.75x - 0.80$. After 500 epochs, the fitted line was $\hat{y} = 2.7433x - 0.8326$.

![Validation observations and the fitted regression line](images/Learned%20Model.png)

*The fitted slope was 0.0067 below the original slope. The intercept was 0.0326 lower. With a finite sample of noisy observations, the line that minimizes training error need not be the line that generated the data.*

## Training the model

I generated 500 inputs uniformly between $-3$ and $3$ and added Gaussian noise with mean 0 and standard deviation 0.5 to the corresponding outputs. I used a random seed of 42 and split the observations into 400 training examples and 100 validation examples.

The model has two parameters, a weight $w$ and a bias $b$. For each training example, the prediction error is $e_i = wx_i + b - y_i$. The objective is to minimize the mean squared error (MSE) over all $N$ training examples.

$$
L = \frac{1}{N}\sum_{i=1}^{N} e_i^2
$$

Increasing the bias by one shifts every prediction up by one. Increasing the weight by one changes each prediction by its own input value, $x_i$. That difference accounts for the extra factor of $x_i$ in the weight gradient.

$$
\frac{\partial L}{\partial w} = \frac{2}{N}\sum_{i=1}^{N} e_i x_i
\qquad
\frac{\partial L}{\partial b} = \frac{2}{N}\sum_{i=1}^{N} e_i
$$

Once per epoch, the training loop computes both gradients over the full training set and subtracts each gradient times the learning rate from its corresponding parameter. The baseline learning rate was 0.05.

## Training and validation loss

![Training and validation mean squared error over 500 epochs](images/Training%20vs%20Validation%20Loss.png)

*By epoch 50, training MSE had reached its final value to four decimal places. The intercept continued to change slightly.*

| Epoch | Training MSE | Validation MSE | Weight | Bias |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 87.4071 | 53.3017 | −1.2043 | −0.3996 |
| 50 | 0.2678 | 0.2230 | 2.7433 | −0.8304 |
| 100 | 0.2678 | 0.2231 | 2.7433 | −0.8326 |
| 450 | 0.2678 | 0.2231 | 2.7433 | −0.8326 |

The training loss is calculated before each update. The validation loss and parameters are logged after it. That timing matters most at epoch 0, when the first update is large.

The noise provides a useful reference point. Even with the original slope and intercept, the expected MSE on new observations is the noise variance, $0.5^2 = 0.25$. Both measured losses were close to that value. The validation set contained only 100 observations, so its slightly lower MSE is plausible from sampling variation alone.

## Additional experiments

### Learning rate

I kept the training budget at 500 epochs and varied the learning rate.

| Learning rate | Final weight | Final bias | Outcome |
| ---: | ---: | ---: | --- |
| 0.00001 | −2.6228 | −0.3527 | The slope was still negative after 500 updates. |
| 0.05 | 2.7433 | −0.8326 | Both parameters stabilized near the original values. |
| 1.0 | NaN | NaN | The updates diverged. |
| 10.0 | NaN | NaN | The updates diverged. |

### Fitting a line to a parabola

I then changed the data-generating function to $y = x^2 + \epsilon$ and kept the same linear model. The fitted line was $\hat{y} = -0.0542x + 2.8168$.

There’s a reason the slope ended up so close to zero. For every positive input, the corresponding negative input has the same squared value. Across a symmetric input distribution, the two sides cancel when estimating the slope. The best line for the population is horizontal at the mean of $x^2$, which is 3 for inputs uniformly distributed between $-3$ and $3$.

The optimizer found a reasonable line. To capture the curvature, I’d need to change what the model can represent. Adding $x^2$ as an input feature would be enough for this example.

## Reproduce the baseline

From the lab directory, run the following commands in a Python 3 environment.

```bash
python3 -m pip install numpy matplotlib
python3 train.py
```

Use the linear data generator, seed 42, a learning rate of 0.05, and 500 epochs. The script prints metrics every 50 epochs, so the last numbered row is epoch 450. The final parameter summary follows the full run.

## Authorship and AI assistance

I ran the training script, varied the learning rate, and changed the target function for the nonlinear experiment. ChatGPT provided the initial training code, suggested experiments, helped interpret the results, and drafted this README.

[Back to the curriculum](../README.md)

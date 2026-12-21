# Lab 3 — PyTorch and GPU Acceleration

In [Lab 2](../02-neural-network/README.md), I implemented backpropagation in NumPy. Before moving on to a more complicated model, I wanted to verify those calculations against PyTorch’s automatic differentiation. I also wanted to know how much time I could save by training on the GPU in my MacBook Pro.

The largest absolute difference between corresponding gradients was **1.332 × 10⁻¹⁵**. The original eight-neuron network trained faster on the CPU. In a separate benchmark, increasing the batch size to 32,768 and the hidden layer to 1,024 neurons gave the GPU an **11.12× speedup** per training step.

## Tensor layout and automatic differentiation

In [tensors.py](tensors.py), transposing a (2, 3) tensor changed its strides from (3, 1) to (1, 3). Moving one column to the right in the transposed view skips three positions in the underlying storage. PyTorch can represent that transpose without copying the data, which explains why the result was noncontiguous.

In [autograd_example.py](autograd_example.py), the input was a leaf tensor with no recorded operation of its own. The result had a `grad_fn` pointing back to the addition that produced it. Calling `backward()` on that scalar result gave a derivative of 11 at the input. I then applied the same mechanism to the loss of the full network.

## Checking the gradients before training

I used the same noisy quadratic data, 640 training examples, and initial parameters in both implementations. The network has one input, eight hidden neurons with a `tanh` activation, and one output. Before the first parameter update, both implementations reported a mean squared error of `17.972118198031342`.

In [gradient_check.py](gradient_check.py), I compared the gradients of all 25 parameters at that point. Checking them before either optimizer took a step kept differences in later parameter updates out of the comparison.

| Parameter | Shape | Maximum absolute difference |
| --- | --- | ---: |
| Input weights (`W1`) | (1, 8) | 2.220e−16 |
| Hidden biases (`b1`) | (1, 8) | 1.332e−15 |
| Output weights (`W2`) | (8, 1) | 2.220e−16 |
| Output bias (`b2`) | (1, 1) | 8.882e−16 |

I also checked one weight independently. I increased and decreased `W1[0, 0]` by $h = 10^{-5}$, held the other 24 parameters fixed, and computed the loss each time. The slope between those two points approximates the derivative.

$$
\frac{\partial L}{\partial w} \approx \frac{L(w+h)-L(w-h)}{2h}
$$

| Method | Gradient for `W1[0, 0]` |
| --- | ---: |
| Central difference | −0.7305210630192959 |
| NumPy backpropagation | −0.7305210628929146 |
| PyTorch autograd | −0.7305210628929149 |

The numerical estimate agreed with both derivatives to within $1.3 \times 10^{-10}$. It only required the forward pass and the loss function, so it provided a check independent of either backward pass.

## Moving the training loop to PyTorch

In [train_autograd.py](train_autograd.py), I replaced the manual gradient calculations with `loss.backward()`. The training and testing MSE matched Lab 2 to six decimal places. I then used [train.py](train.py) to train the network as an `nn.Module` with an optimizer.

```python
optimizer.zero_grad(set_to_none=True)
predictions = model(x_train)
loss = ((predictions - y_train) ** 2).mean()
loss.backward()
optimizer.step()
```

PyTorch records the operations that produce the loss. Calling `backward()` follows those operations in reverse and accumulates gradients on the parameters. That accumulation is why the loop clears the gradients before processing the next batch. The optimizer applies the update in a separate step.

## Precision and device comparisons

I ran 5,000 full-batch updates at a learning rate of 0.03 on a MacBook Pro with an M1 Max and 64 GB of unified memory. I changed the precision on the CPU first, then kept `float32` fixed when switching to the GPU through PyTorch’s Metal Performance Shaders (MPS) backend.

| Device | Precision | Training MSE | Testing MSE | Elapsed time |
| --- | --- | ---: | ---: | ---: |
| CPU | float64 | 0.069005 | 0.077960 | 1.123 s |
| CPU | float32 | 0.069005 | 0.077960 | 1.020 s |
| MPS | float32 | 0.069005 | 0.077960 | 1.918 s |

All three runs produced the same loss at every logged epoch to six decimal places. Smaller numerical differences could still exist. Each elapsed time represents one run.

![Learned quadratic function and training loss on the CPU in double precision](images/Learned%20Function%20%28cpu%20float64%29%20and%20Training%20Loss.png)

*CPU, float64. The PyTorch training loss matched the NumPy baseline to six decimal places.*

![Learned quadratic function and training loss on the CPU in single precision](images/Learned%20Function%20%28cpu%20float32%29%20and%20Training%20Loss.png)

*CPU, float32. Halving the storage per floating-point value from eight bytes to four left the reported MSE unchanged.*

![Learned quadratic function and training loss on the M1 Max GPU in single precision](images/Learned%20Function%20%28mps%20float32%29%20and%20Training%20Loss.png)

*MPS, float32. The GPU took 1.88 times as long as the CPU for this network at the same precision.*

## How workload size affected performance

I used [benchmark.py](benchmark.py) to vary the batch size and hidden layer width independently. The benchmark warms up each workload and synchronizes the GPU around the timed region so that the measurements include completion of the queued work. Speedup is CPU time divided by GPU time. Values above 1 favor the GPU.

### Training time per step

| Batch size | Hidden neurons | CPU (ms) | GPU (ms) | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 640 | 8 | 0.214 | 0.435 | 0.49× |
| 4,096 | 8 | 0.349 | 0.488 | 0.72× |
| 640 | 128 | 0.555 | 0.393 | 1.41× |
| 4,096 | 128 | 1.704 | 0.465 | 3.66× |
| 16,384 | 128 | 5.150 | 0.512 | 10.06× |
| 16,384 | 512 | 11.467 | 1.619 | 7.08× |
| 32,768 | 1,024 | 66.610 | 5.991 | 11.12× |

At the original batch size of 640, widening the hidden layer from 8 to 128 neurons was enough to make the GPU faster. Increasing the batch size alone to 4,096 with eight neurons still favored the CPU.

The largest workload also illustrates the distinction between relative speedup and elapsed time. Its 11.12× speedup came from comparing **the same large network** on both devices. The GPU still took 5.991 ms per step, compared with just 0.214 ms for the original network on the CPU.

### Dense matrix multiplication

| Matrix dimensions | CPU (ms) | GPU (ms) | Speedup |
| ---: | ---: | ---: | ---: |
| 64 × 64 | 0.002 | 0.056 | 0.04× |
| 256 × 256 | 0.030 | 0.058 | 0.52× |
| 1,024 × 1,024 | 1.332 | 0.320 | 4.16× |
| 2,048 × 2,048 | 13.467 | 2.491 | 5.41× |
| 4,096 × 4,096 | 86.214 | 15.801 | 5.46× |

The GPU took nearly the same time for the two smallest products. That pattern is consistent with fixed overhead accounting for much of the elapsed time on small operations. Of the sizes I tested, 1,024 × 1,024 was the first at which the GPU was faster.

## Reloading the model and inspecting its activations

I saved a checkpoint for each configuration. In [inference.py](inference.py), I loaded the MPS checkpoint on the CPU and compared its predictions with the noise-free function $y=x^2$.

| Input | Prediction | Expected value |
| ---: | ---: | ---: |
| −2.50 | 6.2900 | 6.2500 |
| −1.00 | 0.9918 | 1.0000 |
| 0.00 | 0.0838 | 0.0000 |
| 1.00 | 0.9662 | 1.0000 |
| 2.50 | 6.3613 | 6.2500 |

The predictions at −2.5 and 2.5 differ by 0.0713. The target function is symmetric, but the network architecture imposes no requirement that opposite inputs produce identical outputs.

I also used [inspect_activations.py](inspect_activations.py) to evaluate the hidden layer at 500 inputs. This gave me the same (500, 8) activation matrix shape I worked with in Lab 2.

![Learned tanh activations of the eight hidden neurons across 500 inputs](images/Learned%20Hidden%20Neuron%20Activations.png)

*Each curve represents one column of the activation matrix, before the output layer combines the eight values into a prediction.*

## Reproduce the experiments

From `03-pytorch/`, run the following commands in a Python environment with NumPy, Matplotlib, and PyTorch installed.

```bash
python3 tensors.py
python3 autograd_example.py
python3 gradient_check.py
python3 train_autograd.py
python3 train.py --device cpu --dtype float64 --plot
python3 train.py --device cpu --dtype float32 --plot
```

The GPU comparison requires MPS support. Run the MPS training command before the last two scripts so that `model_mps_float32.pt` is available.

```bash
python3 train.py --device mps --dtype float32 --plot
python3 benchmark.py
python3 inference.py
python3 inspect_activations.py
```

## Authorship and AI assistance

I ran the gradient checks, trained the network in all three configurations, benchmarked the CPU and GPU, and inspected the saved model’s predictions and activations. ChatGPT provided instructional code, helped interpret the results, and drafted this README.

[Previous lab — Neural networks](../02-neural-network/README.md) · [Curriculum](../README.md)

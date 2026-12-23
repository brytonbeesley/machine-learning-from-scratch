# Machine Learning from Scratch

I put this curriculum together because I want to understand machine learning well enough to design, train, and evaluate my own models. In particular, I want to understand the mathematics behind the operations I now delegate to a framework like PyTorch.

I began with linear regression, implementing gradient descent in Python using NumPy. I then implemented forward propagation and backpropagation in NumPy for a neural network with one hidden layer. In Lab 4, I trained a convolutional neural network on CIFAR-10. After 20 epochs, validation accuracy was 72.98% without data augmentation and 79.24% with random crops and horizontal flips. Later labs will cover language modeling and retrieval. For the final project, I plan to build a search engine for an archive of text and images.

**Status:**  4 of 15 labs completed.

## How I tested my work

In Lab 3, I gave my NumPy network from Lab 2 and its PyTorch equivalent identical initial parameters and the same 640 training examples. Before the first update, both implementations produced the same mean squared error. Across all 25 parameters, the largest absolute difference between my manually calculated gradients and PyTorch’s autograd results was 1.332 × 10⁻¹⁵.

## Curriculum

| Lab | Focus | Planned work |
| ---: | --- | --- |
| 01 | [Linear regression](01-smallest-model/README.md) · Complete | Vary the learning rate and compare linear fits on linear and nonlinear data. |
| 02 | [Neural networks](02-neural-network/README.md) · Complete | Implement forward propagation and backpropagation in NumPy. |
| 03 | [PyTorch and GPU acceleration](03-pytorch/README.md) · Complete | Check manual gradients against PyTorch autograd and benchmark CPU and GPU throughput across batch sizes. |
| 04 | [Computer vision](04-vision/README.md) · Complete | Train a convolutional classifier and measure the effect of data augmentation on validation accuracy. |
| 05 | Tokenization | Compare character and byte-pair tokenizers by vocabulary size, sequence length, and exact text reconstruction. |
| 06 | Embeddings | Train word embeddings and inspect nearest neighbors using cosine similarity. |
| 07 | Language modeling | Train a next-token predictor and compare samples at different temperatures. |
| 08 | Transformers | Implement causal self-attention and test that future tokens cannot influence earlier predictions. |
| 09 | Training infrastructure | Resume training from a checkpoint and compare the next update with an uninterrupted run. |
| 10 | Small-scale pretraining | Pretrain a small language model and investigate memorization and generalization. |
| 11 | Fine-tuning | Measure the effect of low-rank adaptation on task performance and memory use. |
| 12 | Training vs. retrieval | Compare fine-tuning and retrieval on the same set of questions. |
| 13 | Preference optimization | Evaluate preference optimization on held-out prompts. |
| 14 | Multimodal search | Retrieve images from text queries using a shared embedding space. |
| 15 | Archive intelligence engine | Integrate retrieval and inference, then measure search quality and response time. |

## Reading and reproducing the labs

Each published lab will link from the table to its own README with code, data requirements, setup commands, and results. I’ll document the baseline, what changed between runs, and where the evidence falls short.

## Authorship and AI assistance

I set the learning goals and worked with ChatGPT to design the curriculum. ChatGPT drafted this README. Each lab will describe my implementation and experimental work alongside any AI-generated starter code, explanations, or debugging assistance.

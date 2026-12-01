# NovelGPT

**A small GPT-style language model built from scratch using Python and NumPy.**

NovelGPT is an experimental language model I built to understand how Transformer-based models work internally. Instead of relying on a high-level deep learning framework for the core implementation, I worked through the architecture and implemented key components myself, including the forward pass, loss calculation, and backpropagation.

This project was an opportunity to move beyond simply using AI models and start understanding the mathematics, operations, and engineering decisions behind them.

## Architecture and Configuration

| Component | Configuration |
|---|---|
| Architecture | GPT-style Transformer |
| Implementation | Python and NumPy |
| Model dimension | 64 |
| Attention heads | 4 |
| Head dimension | 16 |
| Feed-forward dimension | 256 |
| Vocabulary size | 50,000 |
| Maximum context length | 256 tokens |
| Training hardware | CPU |

The model contains approximately 6.47 million parameters, based on the architecture configuration.

## Features Implemented

- Token embeddings
- Positional embeddings
- Causal self-attention
- Query, Key and Value projections
- Multi-head attention
- Scaled dot-product attention
- Causal masking
- Softmax attention weights
- Feed-forward network
- GELU activation
- Layer normalization
- Vocabulary projection
- Loss calculation
- Text generation

## Implementing Backpropagation From Scratch

One of the most important parts of this project was implementing backpropagation without relying on automatic differentiation from frameworks such as PyTorch.

I worked through the gradients manually and implemented the backward operations using NumPy.

This involved understanding and calculating:

- Gradients of the loss with respect to the model's logits.
- Gradients for the vocabulary projection weights and biases.
- Gradients through the feed-forward network.
- Gradients through the GELU activation.
- Gradients for layer normalization parameters and inputs.
- Gradient propagation through attention and the model's other components.

This was particularly challenging because I had to understand how gradients move backwards through the computational graph, how they are multiplied by local derivatives, and how contributions from different paths are accumulated.

## Challenges and Lessons Learned

Building NovelGPT exposed me to several practical challenges that are easy to overlook when using prebuilt frameworks.

### 1. Understanding CPU vs GPU computation

I initially trained the model using my CPU. As I worked through the architecture, I began to understand why GPUs are so important in deep learning.

Transformer models perform large amounts of parallel mathematical operations, particularly matrix multiplications. GPUs are designed to handle this kind of workload much more efficiently than typical CPUs.

Training on a CPU significantly limited my experimentation speed and the amount of data I could process.

### 2. Numerical Stability

Another challenge was understanding how numerical values behave throughout a neural network.

I learned that large activations and logits can create numerical stability problems. For example, exponentiating very large logits during a naive softmax implementation can cause overflow. Softmax implementations commonly subtract the maximum logit before exponentiation to improve numerical stability.

I also encountered the possibility of `NaN` values during training. These can arise from unstable numerical operations, excessively large gradients, unsuitable learning rates, or other implementation issues.

This taught me why numerical stability is an important part of building neural networks, not just a mathematical detail.

### 3. Training Limitations

NovelGPT was trained on a CPU, which restricted the amount of training I could realistically perform.

Version 1 learned some patterns from its training data and was able to generate text, as demonstrated in the video. However, it did not learn the data comprehensively. Its outputs reflect limited training rather than broad language understanding.

Training for longer and processing the full dataset with the same CPU-based setup would be impractical for my goals.

## Demo

Watch NovelGPT generate text:

[**View the NovelGPT demo**]## Demo

Watch NovelGPT V1 generate text:

[![NovelGPT V1 Demo](https://img.youtube.com/vi/D01aTWsDnpE/maxresdefault.jpg)](https://youtu.be/D01aTWsDnpE)

The video demonstrates the model's text-generation behaviour after training.

## Version 2 — What's Next?

NovelGPT V1 was about understanding the architecture and implementing its core operations from scratch.

For V2, I plan to focus on improving the training process and model performance.

Planned improvements include:

- **PyTorch:** Moving to PyTorch for tensor operations and automatic differentiation.
- **GPU acceleration:** Using GPU hardware to make training significantly faster.
- **AdamW:** Using the AdamW optimizer for parameter updates.
- **Expanded training:** Training on the full dataset rather than the limited training possible with the V1 setup.
- **Improved experimentation:** Running more training experiments and evaluating the model's performance.

The goal of V2 is to move beyond the initial proof of concept and build a more capable language model.

## Why This Project Matters to Me

I built NovelGPT because I wanted to understand how language models learn, not just how to interact with them.

From implementing attention mechanisms to manually deriving gradients and dealing with numerical stability, every challenge gave me a better understanding of what happens inside a neural network.

**NovelGPT V1 is a starting point. V2 is the next step.**

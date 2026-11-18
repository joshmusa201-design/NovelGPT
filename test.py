


import numpy as np
import model as model_module

np.random.seed(42)

# Import your existing classes
Transformer = model_module.transformer
Train = model_module.Train

# Small test configuration
d_model = 64
vocab_size = 16

transformer_model = Transformer(d_model=d_model, num_heads=4)

trainer = Train(
    tokenizer_vocabulary=vocab_size,
    model_dimension=d_model
)

# Three input tokens and three target tokens
input_tokens = np.array([1, 4, 6])
target_tokens = np.array([4, 6, 2])


# Calculate the actual loss
def calculate_loss():

    output = transformer_model.forward_pass(input_tokens)

    logits = trainer.logits(output)

    probabilities = trainer.softmax(logits)

    loss = trainer.cross_entropy_loss(
        probabilities,
        target_tokens
    )

    return loss


# Initial forward pass
trans_output = transformer_model.forward_pass(input_tokens)

logits = trainer.logits(trans_output)

softmax_output = trainer.softmax(logits)

loss = trainer.cross_entropy_loss(
    softmax_output,
    target_tokens
)

# Analytical gradients from your backward pass
gradients = trainer.backward_pass(
    transformer_model,
    trans_output,
    softmax_output,
    target_tokens,
    model_module.embeddings_layer,
    model_module.position_embeddings
)


# Compare numerical and analytical gradients
def check_gradient(name, parameter, analytical_gradient, indices):

    print(f"\nTesting {name}")

    epsilon = 1e-5

    for index in indices:

        original_value = parameter[index]

        parameter[index] = original_value + epsilon
        plus_loss = calculate_loss()

        parameter[index] = original_value - epsilon
        minus_loss = calculate_loss()

        parameter[index] = original_value

        numerical_gradient = (
            plus_loss - minus_loss
        ) / (2 * epsilon)

        analytical = analytical_gradient[index]

        difference = abs(numerical_gradient - analytical)

        relative_error = difference / max(
            1e-8,
            abs(numerical_gradient) + abs(analytical)
        )

        passed = relative_error < 1e-4

        print(
            f"{index}: numerical={numerical_gradient:.10f}, "
            f"analytical={analytical:.10f}, "
            f"relative_error={relative_error:.3e}, "
            f"{'PASS' if passed else 'FAIL'}"
        )


# Vocabulary projection
check_gradient(
    "Vocabulary weights",
    trainer.w_vocab,
    gradients["w_vocab"],
    [(0, 0), (10, 3), (63, 15)]
)

# FFN
check_gradient(
    "FFN W1",
    transformer_model.W1,
    gradients["W1"],
    [(0, 0), (20, 100), (63, 255)]
)

check_gradient(
    "FFN b1",
    transformer_model.b1,
    gradients["b1"],
    [(0,), (100,), (255,)]
)

check_gradient(
    "FFN W2",
    transformer_model.W2,
    gradients["W2"],
    [(0, 0), (100, 20), (255, 63)]
)

check_gradient(
    "FFN b2",
    transformer_model.b2,
    gradients["b2"],
    [(0,), (20,), (63,)]
)

# LayerNorm 1
check_gradient(
    "LayerNorm gamma1",
    transformer_model.gamma1,
    gradients["gamma1"],
    [(0,), (20,), (63,)]
)

check_gradient(
    "LayerNorm beta1",
    transformer_model.beta1,
    gradients["beta1"],
    [(0,), (20,), (63,)]
)

# LayerNorm 2
check_gradient(
    "LayerNorm gamma2",
    transformer_model.gamma2,
    gradients["gamma2"],
    [(0,), (20,), (63,)]
)

check_gradient(
    "LayerNorm beta2",
    transformer_model.beta2,
    gradients["beta2"],
    [(0,), (20,), (63,)]
)

# Attention output projection
check_gradient(
    "Attention output projection",
    transformer_model.w_o,
    gradients["w_o"],
    [(0, 0), (20, 30), (63, 63)]
)

# Q, K and V weights for every attention head
for head in range(transformer_model.num_heads):

    check_gradient(
        f"Q weights head {head}",
        transformer_model.q_weights[head],
        gradients["q_weights"][head],
        [(0, 0), (20, 5), (63, 15)]
    )

    check_gradient(
        f"K weights head {head}",
        transformer_model.k_weights[head],
        gradients["k_weights"][head],
        [(0, 0), (20, 5), (63, 15)]
    )

    check_gradient(
        f"V weights head {head}",
        transformer_model.v_weights[head],
        gradients["v_weights"][head],
        [(0, 0), (20, 5), (63, 15)]
    )

# Token embeddings
check_gradient(
    "Token embeddings",
    model_module.embeddings_layer,
    gradients["embeddings"],
    [(1, 0), (4, 20), (6, 63)]
)

# Positional embeddings
check_gradient(
    "Positional embeddings",
    model_module.position_embeddings,
    gradients["position_embeddings"],
    [(0, 0), (1, 20), (2, 63)]
)

print("\nALL GRADIENT CHECKS COMPLETED.")

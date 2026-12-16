import numpy as np
import matplotlib.pyplot as plt


rng = np.random.default_rng(42)

# Each example now has one feature, hence shape (800, 1)
x = rng.uniform(-3.0, 3.0, size=(800, 1))

noise = rng.normal(0.0, 0.25, size=x.shape)

# The nonlinear relationship our network must learn.
y = x ** 2 + noise


# Train/validation split
indices = rng.permutation(len(x))
split = int(len(x) * 0.8)

train_indices = indices[:split]
validation_indices = indices[split:]

x_train = x[train_indices]
y_train = y[train_indices]

x_validation = x[validation_indices]
y_validation = y[validation_indices]

hidden_size = 8

W1 = rng.normal(
    0.0,
    np.sqrt(1.0 / 1),
    size=(1, hidden_size)
)

b1 = np.zeros((1, hidden_size))

W2 = rng.normal(
    0.0,
    np.sqrt(1.0 / hidden_size),
    size=(hidden_size, 1)
)

b2 = np.zeros((1, 1))

W1 = np.zeros_like(W1)
b1 = np.zeros_like(b1)

W2 = np.zeros_like(W2)
b2 = np.zeros_like(b2)

learning_rate = 0.03
epochs = 5000

training_losses = []
validation_losses = []

for epoch in range(epochs):

    # Hidden layer
    z1 = x_train @ W1 + b1
    a1 = np.tanh(z1)

    # Output layer
    predictions = a1 @ W2 + b2

    errors = predictions - y_train
    loss = np.mean(errors ** 2)


    # ---------------------------------------------------------
    # BACKPROPAGATION
    # ---------------------------------------------------------

    N = len(x_train)

    # 1. How does loss change when predictions change?
    d_predictions = 2 * (predictions - y_train) / N

    # 2. Gradients for the output layer
    dW2 = a1.T @ d_predictions
    db2 = np.sum(d_predictions, axis=0)

    # 3. Propagate the gradient backward into the hidden layer
    da1 = d_predictions @ W2.T

    # 4. Propagate through tanh
    dz1 = da1 * (1 - a1 ** 2)

    # 5. Gradients for the first layer
    dW1 = x_train.T @ dz1
    db1 = np.sum(dz1, axis=0)


    # ---------------------------------------------------------
    # DEBUGGING (PRINT SHAPES)
    # ---------------------------------------------------------

    if epoch == 0:
        print("x_train:", x_train.shape)
        print("W1:", W1.shape)
        print("b1:", b1.shape)
        print("z1:", z1.shape)
        print("a1:", a1.shape)
        print("W2:", W2.shape)
        print("b2:", b2.shape)
        print("predictions:", predictions.shape)


    # ---------------------------------------------------------
    # GRADIENT DESCENT
    # ---------------------------------------------------------

    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1

    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2


    # ---------------------------------------------------------
    # VALIDATION
    # ---------------------------------------------------------

    validation_z1 = x_validation @ W1 + b1
    validation_a1 = np.tanh(validation_z1)
    validation_predictions = validation_a1 @ W2 + b2

    validation_loss = np.mean(
        (validation_predictions - y_validation) ** 2
    )

    training_losses.append(loss)
    validation_losses.append(validation_loss)

    if epoch % 500 == 0:
        print(
            f"epoch={epoch:4d} "
            f"train_loss={loss:.4f} "
            f"validation_loss={validation_loss:.4f}"
        )


# ---------------------------------------------------------
# VISUALIZE WHAT THE NETWORK LEARNED
# ---------------------------------------------------------

x_line = np.linspace(-3.0, 3.0, 300).reshape(-1, 1)

z1_line = x_line @ W1 + b1
a1_line = np.tanh(z1_line)
y_line = a1_line @ W2 + b2


plt.scatter(
    x_validation,
    y_validation,
    alpha=0.4,
    label="Validation data"
)

plt.plot(
    x_line,
    y_line,
    linewidth=2,
    label="Neural network"
)

plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.show()


plt.plot(training_losses, label="Training loss")
plt.plot(validation_losses, label="Validation loss")

plt.xlabel("Epoch")
plt.ylabel("Mean squared error")
plt.legend()
plt.show()


# ---------------------------------------------------------
# ESTABLISH A PERFORMANCE BASELINE
# ---------------------------------------------------------

def predict(x):
    z1 = x @ W1 + b1
    a1 = np.tanh(z1)
    return a1 @ W2 + b2


train_predictions = predict(x_train)
test_predictions = predict(x_validation)

train_loss = np.mean((train_predictions - y_train) ** 2)
test_loss = np.mean((test_predictions - y_validation) ** 2)

print(f"Training MSE: {train_loss:.6f}")
print(f"Testing MSE:  {test_loss:.6f}")

print("\nLearned parameters:")

print("\nW1:")
print(W1)

print("\nb1:")
print(b1)

print("\nW2:")
print(W2)

print("\nb2:")
print(b2)

print("Output bias:", b2)
print("Mean training target:", np.mean(y_train))


# ---------------------------------------------------------
# CALCULATE THE ACTIVATIONS ACROSS THE INPUT DOMAIN
# ---------------------------------------------------------

import matplotlib.pyplot as plt

x_plot = np.linspace(
    x_train.min(),
    x_train.max(),
    500
).reshape(-1, 1)

z1_plot = x_plot @ W1 + b1
a1_plot = np.tanh(z1_plot)

print("x_plot shape:", x_plot.shape)
print("a1_plot shape:", a1_plot.shape)


# ---------------------------------------------------------
# PLOT THE INDIVIDUAL HIDDEN NUERONS
# ---------------------------------------------------------

fig, axes = plt.subplots(
    2, 4,
    figsize=(16, 7),
    sharex=True,
    sharey=True
)

for j, ax in enumerate(axes.flat):
    ax.plot(x_plot.ravel(), a1_plot[:, j])

    ax.set_title(
        f"Neuron {j + 1}\n"
        f"w={W1[0, j]:.3f}, "
        f"b={b1.ravel()[j]:.3f}"
    )

    ax.set_ylim(-1.1, 1.1)
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.grid(alpha=0.3)

fig.supxlabel("Input (x)")
fig.supylabel("Activation")
fig.suptitle("Learned Hidden Neuron Activations")

plt.tight_layout()
plt.show()


# ---------------------------------------------------------
# CALCULATE THE HIDDEN NEURONS CONTRIBUTIONS TO PREDICTION
# ---------------------------------------------------------

contributions = a1_plot * W2.T

print("Contributions shape:", contributions.shape)

reconstructed = (
    np.sum(contributions, axis=1, keepdims=True)
    + b2
)

standard_predictions = predict(x_plot)

np.testing.assert_allclose(
    reconstructed,
    standard_predictions,
    rtol=1e-7,
    atol=1e-9
)

print("Prediction reconstruction successful.")


# ---------------------------------------------------------
# VISUALIZE CONTRIBUTIONS AND THEIR SUM
# ---------------------------------------------------------

fig, axes = plt.subplots(
    2, 1,
    figsize=(12, 10),
    sharex=True
)

# Individual contributions
for j in range(8):
    axes[0].plot(
        x_plot.ravel(),
        contributions[:, j],
        label=f"Neuron {j + 1}"
    )

axes[0].set_title("Individual Neuron Contributions")
axes[0].set_ylabel("Weighted activation")
axes[0].legend(ncol=4)
axes[0].grid(alpha=0.3)

# Combined output
axes[1].scatter(
    x_train.ravel(),
    y_train.ravel(),
    alpha=0.2,
    s=10,
    label="Training data"
)

axes[1].plot(
    x_plot.ravel(),
    x_plot.ravel() ** 2,
    linestyle="--",
    label="True function"
)

axes[1].plot(
    x_plot.ravel(),
    reconstructed.ravel(),
    linewidth=3,
    label="Combined neuron contributions + bias"
)

axes[1].set_title("Combined Network Output")
axes[1].set_xlabel("Input (x)")
axes[1].set_ylabel("Output (y)")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.show()
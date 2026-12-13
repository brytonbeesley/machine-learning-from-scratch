import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------
# 1. CREATE A DATASET
# ---------------------------------------------------------

rng = np.random.default_rng(42)

x = rng.uniform(-3.0, 3.0, size=500)

# This is the secret relationship our model must discover.
true_w = 2.75
true_b = -0.80

noise = rng.normal(0.0, 0.50, size=x.shape)

y = true_w * x + true_b + noise


# ---------------------------------------------------------
# 2. SPLIT INTO TRAINING AND VALIDATION DATA
# ---------------------------------------------------------

indices = rng.permutation(len(x))

split = int(len(x) * 0.8)

train_indices = indices[:split]
validation_indices = indices[split:]

x_train = x[train_indices]
y_train = y[train_indices]

x_validation = x[validation_indices]
y_validation = y[validation_indices]


# ---------------------------------------------------------
# 3. INITIALIZE THE MODEL
# ---------------------------------------------------------

# The model starts ignorant.
w = rng.normal()
b = rng.normal()

learning_rate = 0.05
epochs = 500

training_losses = []
validation_losses = []


# ---------------------------------------------------------
# 4. TRAIN
# ---------------------------------------------------------

for epoch in range(epochs):

    # FORWARD PASS
    predictions = w * x_train + b

    # LOSS
    errors = predictions - y_train
    training_loss = np.mean(errors ** 2)

    # GRADIENTS
    dw = 2 * np.mean(errors * x_train)
    db = 2 * np.mean(errors)

    # PARAMETER UPDATE
    w = w - learning_rate * dw
    b = b - learning_rate * db

    # VALIDATION
    validation_predictions = w * x_validation + b
    validation_errors = validation_predictions - y_validation
    validation_loss = np.mean(validation_errors ** 2)

    training_losses.append(training_loss)
    validation_losses.append(validation_loss)

    if epoch % 50 == 0:
        print(
            f"epoch={epoch:3d} "
            f"train_loss={training_loss:.4f} "
            f"validation_loss={validation_loss:.4f} "
            f"w={w:.4f} "
            f"b={b:.4f}"
        )


# ---------------------------------------------------------
# 5. INSPECT WHAT THE MODEL LEARNED
# ---------------------------------------------------------

print()
print("True parameters:")
print(f"w = {true_w:.4f}")
print(f"b = {true_b:.4f}")

print()
print("Learned parameters:")
print(f"w = {w:.4f}")
print(f"b = {b:.4f}")


# ---------------------------------------------------------
# 6. VISUALIZE IT
# ---------------------------------------------------------

x_line = np.linspace(-3, 3, 100)
y_line = w * x_line + b

plt.scatter(x_validation, y_validation, alpha=0.5, label="Validation data")
plt.plot(x_line, y_line, label="Learned model")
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

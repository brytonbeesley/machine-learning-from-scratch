import numpy as np
import torch

from data import make_problem


data, parameters = make_problem()

x, y, _, _ = data
W1, b1, W2, b2 = parameters

# ---------------------------------------------------------
# NUMPY: FORWARD PROPAGATION
# ---------------------------------------------------------

z1 = x @ W1 + b1
a1 = np.tanh(z1)
predictions = a1 @ W2 + b2

loss = np.mean((predictions - y) ** 2)

# ---------------------------------------------------------
# NUMPY: BACKPROPAGATION
# ---------------------------------------------------------

N = len(x)

d_predictions = 2 * (predictions - y) / N

dW2 = a1.T @ d_predictions
db2 = np.sum(d_predictions, axis=0, keepdims=True)

da1 = d_predictions @ W2.T
dz1 = da1 * (1 - a1 ** 2)

dW1 = x.T @ dz1
db1 = np.sum(dz1, axis=0, keepdims=True)

# ---------------------------------------------------------
# PYTORCH: CONVERT DATA AND PARAMETERS
# ---------------------------------------------------------

xt = torch.tensor(x, dtype=torch.float64)
yt = torch.tensor(y, dtype=torch.float64)

W1t, b1t, W2t, b2t = [
    torch.tensor(
        p,
        dtype=torch.float64,
        requires_grad=True
    )
    for p in parameters
]

# ---------------------------------------------------------
# PYTORCH: FORWARD PROPAGATION
# ---------------------------------------------------------

z1t = xt @ W1t + b1t
a1t = torch.tanh(z1t)
predictionst = a1t @ W2t + b2t

losst = torch.mean((predictionst - yt) ** 2)

z1t.retain_grad()
a1t.retain_grad()
predictionst.retain_grad()

# ---------------------------------------------------------
# PYTORCH: BACKPROPAGATION
# ---------------------------------------------------------

losst.backward()

print("Prediction gradient:", predictionst.grad.shape)
print("Activation gradient:", a1t.grad.shape)
print("Pre-activation gradient:", z1t.grad.shape)

np.testing.assert_allclose(
    predictionst.grad.numpy(),
    d_predictions,
    atol=1e-12,
    rtol=1e-10
)

np.testing.assert_allclose(
    a1t.grad.numpy(),
    da1,
    atol=1e-12,
    rtol=1e-10
)

np.testing.assert_allclose(
    z1t.grad.numpy(),
    dz1,
    atol=1e-12,
    rtol=1e-10
)

# ---------------------------------------------------------
# COMPARE RESULTS
# ---------------------------------------------------------

print("NumPy loss:", loss)
print("PyTorch loss:", losst.item())

manual_gradients = {
    "W1": dW1,
    "b1": db1,
    "W2": dW2,
    "b2": db2
}

automatic_gradients = {
    "W1": W1t.grad,
    "b1": b1t.grad,
    "W2": W2t.grad,
    "b2": b2t.grad
}

for name in manual_gradients:
    manual = manual_gradients[name]
    automatic = automatic_gradients[name].numpy()

    max_difference = np.max(
        np.abs(manual - automatic)
    )

    print(
        f"{name}: "
        f"shape={automatic.shape}, "
        f"max_difference={max_difference:.3e}"
    )

    np.testing.assert_allclose(
        manual,
        automatic,
        rtol=1e-10,
        atol=1e-12
    )

print("All gradients agree.")

# ---------------------------------------------------------
# VERIFY GRADIENT USING NUMERICAL DIFFERENTIATION
# ---------------------------------------------------------

def evaluate_loss(x, y, W1, b1, W2, b2):
    z1 = x @ W1 + b1
    a1 = np.tanh(z1)
    predictions = a1 @ W2 + b2

    return np.mean((predictions - y) ** 2)


h = 1e-5

W1_plus = W1.copy()
W1_minus = W1.copy()

W1_plus[0, 0] += h
W1_minus[0, 0] -= h

loss_plus = evaluate_loss(
    x, y, W1_plus, b1, W2, b2
)

loss_minus = evaluate_loss(
    x, y, W1_minus, b1, W2, b2
)

numerical_gradient = (
    (loss_plus - loss_minus) / (2 * h)
)

print("Numerical:", numerical_gradient)
print("Manual:", dW1[0, 0])
print("Autograd:", W1t.grad[0, 0].item())
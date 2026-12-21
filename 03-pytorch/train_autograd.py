import torch

from data import make_problem, LEARNING_RATE, EPOCHS


data, parameters = make_problem()

# Convert the observations to PyTorch tensors.
x_train, y_train, x_test, y_test = [
    torch.tensor(a, dtype=torch.float64)
    for a in data
]

# Convert the trainable parameters.
W1, b1, W2, b2 = [
    torch.tensor(
        p,
        dtype=torch.float64,
        requires_grad=True
    )
    for p in parameters
]

parameters = [W1, b1, W2, b2]


def forward(x):
    z1 = x @ W1 + b1
    a1 = torch.tanh(z1)
    predictions = a1 @ W2 + b2

    return predictions


for epoch in range(EPOCHS):

    # -----------------------------------------------------
    # CLEAR PREVIOUS GRADIENTS
    # -----------------------------------------------------

    for parameter in parameters:
        parameter.grad = None

    # -----------------------------------------------------
    # FORWARD PROPAGATION
    # -----------------------------------------------------

    predictions = forward(x_train)

    loss = torch.mean(
        (predictions - y_train) ** 2
    )

    # -----------------------------------------------------
    # BACKPROPAGATION
    # -----------------------------------------------------

    loss.backward()

    # -----------------------------------------------------
    # GRADIENT DESCENT
    # -----------------------------------------------------

    with torch.no_grad():
        for parameter in parameters:
            parameter -= LEARNING_RATE * parameter.grad

    # -----------------------------------------------------
    # REPORT PROGRESS
    # -----------------------------------------------------

    if epoch % 500 == 0:
        print(
            f"epoch={epoch:4d} "
            f"loss={loss.item():.6f}"
        )


with torch.no_grad():
    train_predictions = forward(x_train)
    test_predictions = forward(x_test)

    train_loss = torch.mean(
        (train_predictions - y_train) ** 2
    )

    test_loss = torch.mean(
        (test_predictions - y_test) ** 2
    )

print(f"Training MSE: {train_loss.item():.6f}")
print(f"Testing MSE:  {test_loss.item():.6f}")
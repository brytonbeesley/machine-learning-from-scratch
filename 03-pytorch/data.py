import numpy as np

HIDDEN_SIZE = 8
LEARNING_RATE = 0.03
EPOCHS = 5000


def make_problem():
    rng = np.random.default_rng(42)

    # Generate observations.
    x = rng.uniform(-3, 3, size=(800, 1))
    noise = rng.normal(0, 0.25, size=x.shape)

    y = x ** 2 + noise

    # Randomly divide the observations.
    indices = rng.permutation(len(x))
    split = int(0.8 * len(x))

    train_indices = indices[:split]
    test_indices = indices[split:]

    x_train = x[train_indices]
    y_train = y[train_indices]

    x_test = x[test_indices]
    y_test = y[test_indices]

    # Reproduce the original parameter initialization.
    W1 = rng.normal(
        0.0,
        np.sqrt(1.0 / 1),
        size=(1, HIDDEN_SIZE)
    )

    b1 = np.zeros((1, HIDDEN_SIZE))

    W2 = rng.normal(
        0.0,
        np.sqrt(1.0 / HIDDEN_SIZE),
        size=(HIDDEN_SIZE, 1)
    )

    b2 = np.zeros((1, 1))

    data = (x_train, y_train, x_test, y_test)
    parameters = (W1, b1, W2, b2)

    return data, parameters
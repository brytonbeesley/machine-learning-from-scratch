import argparse
import time

import matplotlib.pyplot as plt
import torch

from torch import nn

from data import make_problem, LEARNING_RATE, EPOCHS
from model import QuadraticNetwork


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()


def train(device_name, precision, plot=False):

    device = torch.device(device_name)

    dtype = {
        "float32": torch.float32,
        "float64": torch.float64
    }[precision]

    if device.type == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable.")

        if dtype == torch.float64:
            raise ValueError("MPS does not support FP64.")

    # -----------------------------------------------------
    # DATA
    # -----------------------------------------------------

    data, parameters = make_problem()

    x_train, y_train, x_test, y_test = [
        torch.tensor(a, dtype=dtype, device=device)
        for a in data
    ]

    # -----------------------------------------------------
    # MODEL
    # -----------------------------------------------------

    model = QuadraticNetwork()

    # Set precision before copying the initial parameters.
    model.to(dtype=dtype)

    model.load_numpy_parameters(parameters)

    # Move the initialized model to the selected device.
    model.to(device)

    print("Device:", next(model.parameters()).device)
    print("Precision:", next(model.parameters()).dtype)

    # -----------------------------------------------------
    # LOSS FUNCTION AND OPTIMIZER
    # -----------------------------------------------------

    loss_function = nn.MSELoss()

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # -----------------------------------------------------
    # TRAINING
    # -----------------------------------------------------

    model.train()

    loss_history = []
    epoch_history = []

    synchronize(device)
    start = time.perf_counter()

    for epoch in range(EPOCHS):

        optimizer.zero_grad(set_to_none=True)

        predictions = model(x_train)

        assert predictions.shape == y_train.shape

        loss = loss_function(
            predictions,
            y_train
        )

        loss.backward()

        optimizer.step()

        if epoch % 500 == 0:
            loss_value = loss.item()

            epoch_history.append(epoch)
            loss_history.append(loss_value)

            print(
                f"epoch={epoch:4d} "
                f"loss={loss_value:.6f}"
            )

    synchronize(device)
    elapsed = time.perf_counter() - start

    # -----------------------------------------------------
    # EVALUATION
    # -----------------------------------------------------

    model.eval()

    with torch.no_grad():
        train_predictions = model(x_train)
        test_predictions = model(x_test)

        train_loss = loss_function(
            train_predictions, y_train
        ).item()

        test_loss = loss_function(
            test_predictions, y_test
        ).item()

    print(f"Training MSE: {train_loss:.6f}")
    print(f"Testing MSE:  {test_loss:.6f}")
    print(f"Elapsed time: {elapsed:.3f} seconds")

    # -----------------------------------------------------
    # SAVE MODEL
    # -----------------------------------------------------

    filename = f"model_{device_name}_{precision}.pt"

    torch.save(model.state_dict(), filename)

    print("Saved:", filename)

    # -----------------------------------------------------
    # VISUALIZATION
    # -----------------------------------------------------

    if plot:

        x_plot = torch.linspace(
            -3, 3, 500,
            dtype=dtype,
            device=device
        ).reshape(-1, 1)

        with torch.no_grad():
            y_plot = model(x_plot)

        x_plot = x_plot.cpu().numpy()
        y_plot = y_plot.cpu().numpy()

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        axes[0].scatter(
            x_train.cpu().numpy(),
            y_train.cpu().numpy(),
            s=8,
            alpha=0.25,
            label="Training observations"
        )

        axes[0].scatter(
            x_test.cpu().numpy(),
            y_test.cpu().numpy(),
            s=8,
            alpha=0.35,
            label="Testing observations"
        )

        axes[0].plot(
            x_plot,
            x_plot ** 2,
            label="True function"
        )

        axes[0].plot(
            x_plot,
            y_plot,
            label="Neural network"
        )

        axes[0].set_title(f"Learned function ({device_name})")
        axes[0].set_xlabel("x")
        axes[0].set_ylabel("y")
        axes[0].legend()

        axes[1].plot(
            epoch_history,
            loss_history
        )

        axes[1].set_yscale("log")
        axes[1].set_title("Training loss")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("MSE")

        plt.tight_layout()
        plt.show()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        choices=["cpu", "mps"],
        default="cpu"
    )

    parser.add_argument(
        "--dtype",
        choices=["float32", "float64"],
        default="float32"
    )

    parser.add_argument(
        "--plot",
        action="store_true"
    )

    args = parser.parse_args()

    train(args.device, args.dtype, args.plot)
"""Lab 4, exercises 8.3 and 8.6 — softmax, cross-entropy and logit gradients."""

import argparse

import numpy as np


def softmax(logits):
    """8.3 — Convert each row of class scores to probabilities."""
    probabilities = np.array(logits, dtype=np.float64, copy=True)
    rows, classes = probabilities.shape

    for i in range(rows):
        # Subtracting a constant preserves the ratios and prevents overflow.
        maximum = probabilities[i].max()
        for j in range(classes):
            probabilities[i, j] = np.exp(probabilities[i, j] - maximum)

        row_sum = probabilities[i].sum()
        for j in range(classes):
            probabilities[i, j] /= row_sum

    return probabilities


def show_softmax():
    """8.3 — The last two rows differ by a constant and give the same result."""
    logits = np.array([[2, 1, 0], [0, 1, 2], [1000, 1001, 1002]])
    probabilities = softmax(logits)
    print("Logits:\n", logits)
    print("Probabilities:\n", probabilities)
    print("Row sums:", probabilities.sum(axis=1))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    np.testing.assert_allclose(probabilities[1], probabilities[2])


def manual_cross_entropy(logits, labels):
    """8.6 — Return mean loss and its gradient with respect to the logits."""
    logits = np.asarray(logits, dtype=np.float64)
    probabilities = softmax(logits)
    one_hot = np.zeros_like(probabilities)
    losses = []
    for i, correct_class in enumerate(labels):
        one_hot[i, correct_class] = 1
        # Equivalent to -log(p_correct), even when p_correct rounds to zero.
        shifted = logits[i] - logits[i].max()
        losses.append(np.log(np.exp(shifted).sum()) - shifted[correct_class])

    # Averaging the loss scales every example's gradient by 1 / N.
    gradients = (probabilities - one_hot) / len(labels)
    return np.mean(losses), gradients


def pytorch_cross_entropy(logits, labels):
    """8.6 — Give CrossEntropyLoss raw logits and let autograd differentiate."""
    import torch
    from torch import nn

    z = torch.tensor(logits, dtype=torch.float64, requires_grad=True)
    y = torch.tensor(labels, dtype=torch.long)
    loss = nn.CrossEntropyLoss()(z, y)
    loss.backward()
    return loss.item(), z.grad.detach().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("softmax", help="8.3 — examine probabilities and row sums")
    commands.add_parser("manual", help="8.6 — calculate loss and gradients in NumPy")
    commands.add_parser("automatic", help="8.6 — calculate loss and gradients in PyTorch")
    commands.add_parser("compare", help="8.6 — verify both loss and gradients")
    command = parser.parse_args().command
    if command == "softmax":
        show_softmax()
        return

    logits = np.array([[2.0, 1.0, 0.0], [0.5, 1.5, 2.5]])
    labels = np.array([0, 2])

    if command in ("manual", "compare"):
        manual_loss, manual_grad = manual_cross_entropy(logits, labels)
        print("Probabilities:\n", softmax(logits))
        print("Manual loss:", manual_loss)
        print("Manual gradients:\n", manual_grad)

    if command in ("automatic", "compare"):
        torch_loss, torch_grad = pytorch_cross_entropy(logits, labels)
        print("PyTorch loss:", torch_loss)
        print("PyTorch gradients:\n", torch_grad)

    if command == "compare":
        print("Maximum gradient difference:", np.abs(manual_grad - torch_grad).max())
        np.testing.assert_allclose(manual_loss, torch_loss, atol=1e-15, rtol=0)
        np.testing.assert_allclose(manual_grad, torch_grad, atol=1e-15, rtol=0)
        print("Loss and gradients agree.")


if __name__ == "__main__":
    main()

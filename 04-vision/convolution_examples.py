"""Lab 4, exercises 3.5–5.1. Place beside convolution.py in 04-vision/."""

import argparse
import json
from pathlib import Path

import numpy as np

from convolution import conv2d_manual


VERTICAL = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64)
KERNELS = {
    "Vertical edges": VERTICAL,
    "Horizontal edges": VERTICAL.T.copy(),
    "Sharpening": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float64),
    "Averaging blur": np.ones((3, 3), dtype=np.float64) / 9,
}


def plot_filters(image, title):
    """3.5 — Compare four manual filters on one grayscale image."""
    import matplotlib.pyplot as plt

    maps = {name: conv2d_manual(image, k) for name, k in KERNELS.items()}
    edges = ("Vertical edges", "Horizontal edges")
    # One symmetric scale makes the two edge responses comparable.
    limit = max(float(np.abs(maps[name]).max()) for name in edges) or 1.0

    fig, axes = plt.subplots(1, 5, figsize=(12, 3))
    axes[0].imshow(image, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(title)
    for ax, (name, values) in zip(axes[1:], maps.items()):
        if name in edges:
            ax.imshow(values, cmap="coolwarm", vmin=-limit, vmax=limit)
        else:
            ax.imshow(values, cmap="gray", vmin=0, vmax=1)
        ax.set_title(name)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    return fig


def show_filters():
    import matplotlib.pyplot as plt
    from torchvision import datasets, transforms

    dataset = datasets.CIFAR10(
        root=str(Path(__file__).resolve().parent / "data"),
        train=True,
        download=False,
        transform=transforms.Compose([transforms.Grayscale(), transforms.ToTensor()]),
    )
    image, label = dataset[2]
    plot_filters(image.squeeze(0).numpy(), dataset.classes[label])
    plt.show()


def verify_manual(x=None, randomx=False):
    """4.1 — Check one valid convolution against PyTorch."""
    import torch
    import torch.nn.functional as F

    if x is not None and randomx:
        raise ValueError("Choose either a supplied matrix or a random one.")
    if randomx:
        x = np.random.default_rng().integers(0, 2, size=(5, 5))
        print(x)
    elif x is None:
        x = [[0, 0, 1, 1, 1]] * 5

    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) < 3:
        raise ValueError("Expected a 2D matrix at least 3 by 3.")

    # Add batch and channel axes, then remove only those two axes.
    expected = F.conv2d(torch.tensor(x)[None, None], torch.tensor(VERTICAL)[None, None])
    actual = conv2d_manual(x, VERTICAL)
    np.testing.assert_allclose(actual, expected[0, 0].numpy(), rtol=1e-10, atol=1e-10)
    print("Manual and PyTorch convolutions agree.")


def inspect_shapes():
    """4.3 and 5.1 — Pool the feature maps from the convolution."""
    import torch
    from torch import nn

    conv = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)
    pool = nn.MaxPool2d(kernel_size=2, stride=2)
    images = torch.randn(128, 3, 32, 32)
    with torch.no_grad():
        feature_maps = conv(images)
        pooled = pool(feature_maps)

    print("Weights:", conv.weight.shape)
    print("Biases:", conv.bias.shape)
    print("Images:", images.shape)
    print("Feature maps:", feature_maps.shape)
    print("Pooled maps:", pooled.shape)


def inspect_gradients():
    """4.5 — Each weight contributes at all four output positions."""
    import torch
    import torch.nn.functional as F

    x = torch.arange(1, 10, dtype=torch.float64).reshape(1, 1, 3, 3)
    kernel = torch.ones((1, 1, 2, 2), dtype=torch.float64, requires_grad=True)
    z = F.conv2d(x, kernel)
    loss = z.sum()
    loss.backward()
    print("Feature map:", z)
    print("Kernel gradient:", kernel.grad)
    # For the upper-left weight, the four inputs are 1, 2, 4 and 5.
    assert kernel.grad[0, 0, 0, 0].item() == 1 + 2 + 4 + 5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("filters", help="3.5 — plot CIFAR-10 filters")
    verify = commands.add_parser("verify", help="4.1 — compare with PyTorch")
    inputs = verify.add_mutually_exclusive_group()
    inputs.add_argument("--x", type=json.loads, help="2D matrix as JSON")
    inputs.add_argument("--randomx", action="store_true", help="random binary matrix")
    commands.add_parser("shapes", help="4.3 and 5.1 — convolution and pooling")
    commands.add_parser("gradients", help="4.5 — shared kernel gradients")
    args = parser.parse_args()
    if args.command == "filters":
        show_filters()
    elif args.command == "verify":
        verify_manual(args.x, args.randomx)
    elif args.command == "shapes":
        inspect_shapes()
    else:
        inspect_gradients()


if __name__ == "__main__":
    main()

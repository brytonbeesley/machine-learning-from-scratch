import numpy as np
import matplotlib.pyplot as plt

from torchvision.datasets import CIFAR10
from torchvision import transforms

if __name__ == "__main__":
    dataset = CIFAR10(
        root="./data",
        train=True,
        download=True,
        transform=transforms.ToTensor()
    )

    image, label = dataset[0]

    print("Dataset size:", len(dataset))
    print("Image shape:", image.shape)
    print("Image dtype:", image.dtype)
    print("Minimum:", image.min().item())
    print("Maximum:", image.max().item())
    print("Label:", label)
    print("Class:", dataset.classes[label])

    fig, axes = plt.subplots(1, 4, figsize=(12, 3))

    axes[0].imshow(image.permute(1, 2, 0))
    axes[0].set_title(dataset.classes[label])

    for c, name in enumerate(["Red", "Green", "Blue"]):
        axes[c + 1].imshow(
            image[c],
            cmap="gray",
            vmin=0,
            vmax=1
        )
        axes[c + 1].set_title(name)

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.show()


import torch

from torch.utils.data import DataLoader, Subset

MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)


def make_transform(augment=False):
    operations = []

    if augment:
        operations.extend([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(p=0.5)
        ])

    operations.extend([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])

    return transforms.Compose(operations)


def make_loaders(
    batch_size=128,
    augment=False,
    seed=42
):
    train_source = CIFAR10(
        root="./data",
        train=True,
        download=True,
        transform=make_transform(augment)
    )

    val_source = CIFAR10(
        root="./data",
        train=True,
        download=False,
        transform=make_transform(False)
    )

    test_set = CIFAR10(
        root="./data",
        train=False,
        download=True,
        transform=make_transform(False)
    )

    generator = torch.Generator().manual_seed(seed)

    indices = torch.randperm(
        len(train_source),
        generator=generator
    ).tolist()

    train_set = Subset(train_source, indices[:45000])
    val_set = Subset(val_source, indices[45000:])

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed)
    )

    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return (
        train_loader,
        val_loader,
        test_loader,
        train_source.classes
    )
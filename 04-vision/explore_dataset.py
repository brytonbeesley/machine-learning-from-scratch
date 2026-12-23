"""Explore CIFAR-10 image representations before Lab 4's manual convolution."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from torchvision import datasets, transforms


DATA_ROOT = Path(__file__).resolve().parent / "data"


def inspect_dataset(dataset):
    print("\n1. CIFAR-10 training set")
    print("Dataset type:", type(dataset))
    print("Number of images:", len(dataset))
    print("Classes:", dataset.classes)


def inspect_image(dataset, index):
    image, label = dataset[index]
    class_name = dataset.classes[label]

    print(f"\n2. Original image at index {index}")
    print("Image type:", type(image))
    print("Size (width, height):", image.size)
    print("Color mode:", image.mode)
    print("Label:", label)
    print("Class:", class_name)

    pixels = np.asarray(image)
    print("NumPy shape (height, width, channels):", pixels.shape)
    print("Pixel dtype:", pixels.dtype)
    print("Top-left pixel (RGB):", pixels[0, 0])
    return image, class_name


def inspect_grayscale(image):
    gray_image = transforms.Grayscale()(image)
    gray_pixels = np.asarray(gray_image)

    print("\n3. Grayscale image")
    print("Image type:", type(gray_image))
    print("Size (width, height):", gray_image.size)
    print("Color mode:", gray_image.mode)
    print("NumPy shape (height, width):", gray_pixels.shape)
    print("Pixel dtype:", gray_pixels.dtype)
    return gray_image


def inspect_tensors(image, gray_image):
    # For these 8-bit images, ToTensor scales values from [0, 255] to [0, 1].
    to_tensor = transforms.ToTensor()
    color_tensor = to_tensor(image)
    gray_tensor = to_tensor(gray_image)

    print("\n4. PyTorch tensors (channels, height, width)")
    print("RGB shape:", color_tensor.shape)
    print("Grayscale shape:", gray_tensor.shape)
    print("Grayscale dtype:", gray_tensor.dtype)
    print("Grayscale minimum:", gray_tensor.min().item())
    print("Grayscale maximum:", gray_tensor.max().item())
    return gray_tensor


def inspect_pipeline(dataset, index, expected):
    # CIFAR10 applies the transform when a sample is retrieved.
    dataset.transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.ToTensor(),
    ])
    tensor, _ = dataset[index]

    print(f"\n5. Composed transforms at index {index}")
    print("Transformed sample type:", type(tensor))
    print("Shape before squeeze:", tensor.shape)
    np.testing.assert_array_equal(tensor.numpy(), expected.numpy())
    print("Composed and step-by-step transforms agree.")

    # conv2d_manual expects a two-dimensional NumPy array.
    image = tensor.squeeze(0)
    print("Shape after squeeze(0):", image.shape)
    image_array = image.numpy()
    print("Manual convolution input type:", type(image_array))
    print("Manual convolution input shape:", image_array.shape)


def show_image(image, class_name):
    plt.imshow(image)
    plt.title(class_name)
    plt.axis("off")
    plt.show()


def main():
    dataset = datasets.CIFAR10(root=str(DATA_ROOT), train=True, download=False)
    index = 1000
    inspect_dataset(dataset)
    image, class_name = inspect_image(dataset, index)
    gray_image = inspect_grayscale(image)
    gray_tensor = inspect_tensors(image, gray_image)
    inspect_pipeline(dataset, index, gray_tensor)
    show_image(image, class_name)


if __name__ == "__main__":
    main()

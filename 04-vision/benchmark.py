import matplotlib.pyplot as plt
import time

import torch
from torch import nn

from dataset import make_loaders
from model import ImageCNN


DEVICE = torch.device("mps")

BATCH_SIZES = [32, 64, 128, 256, 512]
LEARNING_RATE = 0.001
SEED = 42
WARMUP_STEPS = 5


def train_step(model, images, labels, criterion, optimizer):
    images = images.to(DEVICE)
    labels = labels.to(DEVICE)

    optimizer.zero_grad(set_to_none=True)

    logits = model(images)
    loss = criterion(logits, labels)

    loss.backward()
    optimizer.step()


def benchmark(batch_size):
    torch.manual_seed(SEED)

    train_loader, _, _, _ = make_loaders(
        batch_size=batch_size,
        augment=False,
        seed=SEED,
    )

    model = ImageCNN().to(DEVICE)
    model.train()

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    # Warm up the GPU.
    for i, (images, labels) in enumerate(train_loader):
        train_step(
            model, images, labels, criterion, optimizer
        )

        if i + 1 >= WARMUP_STEPS:
            break

    # Wait for warmup computations to finish.
    torch.mps.synchronize()

    images_processed = 0
    start = time.perf_counter()

    # Train for one complete epoch.
    for images, labels in train_loader:
        train_step(
            model, images, labels, criterion, optimizer
        )

        images_processed += images.shape[0]

    # Wait for training computations to finish.
    torch.mps.synchronize()

    elapsed = time.perf_counter() - start
    throughput = images_processed / elapsed

    allocated_memory = (
        torch.mps.current_allocated_memory() / 1024**2
    )

    driver_memory = (
        torch.mps.driver_allocated_memory() / 1024**2
    )

    return {
        "batch_size": batch_size,
        "images_processed": images_processed,
        "seconds": elapsed,
        "throughput": throughput,
        "allocated_mb": allocated_memory,
        "driver_mb": driver_memory,
    }


if __name__ == "__main__":
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available.")

    results = []

    for batch_size in BATCH_SIZES:
        torch.mps.empty_cache()

        result = benchmark(batch_size)
        results.append(result)

        print(
            f"Batch size: {batch_size:>3} | "
            f"Time: {result['seconds']:>7.2f}s | "
            f"Throughput: {result['throughput']:>8.2f} img/s | "
            f"Allocated: {result['allocated_mb']:>7.2f} MiB | "
            f"Driver: {result['driver_mb']:>7.2f} MiB"
        )

    best = max(results, key=lambda r: r["throughput"])

    print(f"\nOptimal tested batch size: {best['batch_size']}")

    plt.plot(
        [r["batch_size"] for r in results],
        [r["throughput"] for r in results],
        marker="o",
    )

    plt.xlabel("Batch Size")
    plt.ylabel("Images per Second")
    plt.title("CNN Training Throughput — M1 Max")
    plt.xticks(BATCH_SIZES)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
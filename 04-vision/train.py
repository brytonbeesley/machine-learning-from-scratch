import argparse
import json
import random
import time

from pathlib import Path

import numpy as np
import torch

from torch import nn

from dataset import make_loaders, MEAN, STD
from model import ImageCNN


DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

ARTIFACTS = Path("artifacts")
ARTIFACTS.mkdir(exist_ok=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def synchronize():
    if DEVICE.type == "mps":
        torch.mps.synchronize()


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None

    model.train(training)

    loss_sum = torch.zeros((), device=DEVICE)
    correct = torch.zeros(
        (), dtype=torch.int64, device=DEVICE
    )

    total = 0

    with torch.set_grad_enabled(training):

        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)

            loss_sum += loss.detach() * batch_size

            correct += (
                logits.detach().argmax(dim=1) == labels
            ).sum()

            total += batch_size

    return {
        "loss": loss_sum.item() / total,
        "accuracy": correct.item() / total
    }


def train(
    epochs=20,
    batch_size=128,
    augment=False,
    name="baseline",
    seed=42,
    learning_rate=0.001,
    model_factory=ImageCNN
):
    set_seed(seed)

    train_loader, val_loader, _, classes = make_loaders(
        batch_size=batch_size,
        augment=augment,
        seed=seed
    )

    model = model_factory().to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    best_val_loss = float("inf")
    history = []

    for epoch in range(1, epochs + 1):

        synchronize()
        start = time.perf_counter()

        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        synchronize()
        training_seconds = time.perf_counter() - start

        val_metrics = run_epoch(
            model,
            val_loader,
            criterion
        )

        record = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "training_seconds": training_seconds
        }

        history.append(record)

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Train loss: {record['train_loss']:.4f} | "
            f"Train acc: {record['train_accuracy']:.2%} | "
            f"Val loss: {record['val_loss']:.4f} | "
            f"Val acc: {record['val_accuracy']:.2%} | "
            f"{training_seconds:.2f}s"
        )

        if val_metrics["loss"] < best_val_loss:

            best_val_loss = val_metrics["loss"]

            torch.save({
                "epoch": epoch,
                "model_name": model_factory.__name__,
                "model_state_dict": {
                    key: value.detach().cpu()
                    for key, value in model.state_dict().items()
                },
                "classes": classes,
                "mean": MEAN,
                "std": STD,
                "augment": augment,
                "seed": seed,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"]
            }, ARTIFACTS / f"{name}_best.pt")

        with open(
            ARTIFACTS / f"{name}_history.json", "w"
        ) as f:
            json.dump(history, f, indent=2)

    return history


def sanity_check():
    set_seed(42)

    loader, _, _, _ = make_loaders(augment=False)

    images, labels = next(iter(loader))

    images = images[:32].to(DEVICE)
    labels = labels[:32].to(DEVICE)

    model = ImageCNN().to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    for step in range(200):
        optimizer.zero_grad(set_to_none=True)

        logits = model(images)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        if step % 25 == 0 or step == 199:
            accuracy = (
                logits.argmax(dim=1) == labels
            ).float().mean()

            print(
                f"Step {step:3d} "
                f"loss={loss.item():.4f} "
                f"accuracy={accuracy.item():.2%}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--sanity-check", action="store_true")
    parser.add_argument("--name", default="baseline")

    args = parser.parse_args()

    print(f"Device: {DEVICE}")

    if args.sanity_check:
        sanity_check()
    else:
        train(
            epochs=args.epochs,
            batch_size=args.batch_size,
            augment=args.augment,
            name=args.name
        )

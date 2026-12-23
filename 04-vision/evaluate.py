import torch
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from dataset import make_loaders
from model import ImageCNN, DenseClassifier, AveragePoolCNN
from train import DEVICE

model_types = {
    "ImageCNN": ImageCNN,
    "DenseClassifier": DenseClassifier,
    "AveragePoolCNN": AveragePoolCNN
}


def load_model(path):
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    model = model_types[checkpoint["model_name"]]()

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)
    model.eval()

    return model, checkpoint


@torch.inference_mode()
def collect_predictions(model, loader):
    targets = []
    predictions = []
    probabilities = []

    device = next(model.parameters()).device

    for images, labels in loader:
        logits = model(images.to(device))

        probs = torch.softmax(logits, dim=1)

        targets.append(labels.cpu())
        predictions.append(probs.argmax(dim=1).cpu())
        probabilities.append(probs.cpu())

    return (
        torch.cat(targets).numpy(),
        torch.cat(predictions).numpy(),
        torch.cat(probabilities).numpy()
    )


def evaluate(model, loader, classes, name):
    targets, predictions, probs = collect_predictions(
        model, loader
    )

    print(
        "Accuracy:",
        accuracy_score(targets, predictions)
    )

    print(classification_report(
        targets,
        predictions,
        labels=list(range(10)),
        target_names=classes,
        digits=4,
        zero_division=0
    ))

    cm = confusion_matrix(
        targets,
        predictions,
        labels=list(range(10))
    )

    fig, ax = plt.subplots(figsize=(10, 9))

    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=classes
    ).plot(ax=ax, cmap="Blues", xticks_rotation=45)

    plt.tight_layout()

    plt.savefig(
        f"artifacts/{name}_confusion_matrix.png",
        dpi=150
    )

    plt.show()

    return targets, predictions, probs
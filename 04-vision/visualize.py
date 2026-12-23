import json
import math
import matplotlib.pyplot as plt
import numpy as np
import torch

from matplotlib.patches import Rectangle
from dataset import MEAN, STD


def plot_history(name):
    with open(f"artifacts/{name}_history.json") as f:
        history = json.load(f)

    epochs = [r["epoch"] for r in history]

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 4)
    )

    axes[0].plot(
        epochs,
        [r["train_loss"] for r in history],
        label="Training"
    )

    axes[0].plot(
        epochs,
        [r["val_loss"] for r in history],
        label="Validation"
    )

    axes[0].set_title("Cross-entropy loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(
        epochs,
        [r["train_accuracy"] for r in history],
        label="Training"
    )

    axes[1].plot(
        epochs,
        [r["val_accuracy"] for r in history],
        label="Validation"
    )

    axes[1].set_title("Classification accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(
        f"artifacts/{name}_learning_curves.png",
        dpi=150
    )
    plt.show()


def plot_kernels(model, name):
    weights = (
        model.features[0]
        .weight.detach()
        .cpu()
    )

    # (32, 3, 3, 3) -> (32, H, W, C)
    weights = weights.permute(0, 2, 3, 1)

    # Shared symmetric scale across all filters.
    limit = weights.abs().max().clamp_min(1e-8)

    display_weights = (
        weights / (2 * limit) + 0.5
    ).clamp(0, 1)

    fig, axes = plt.subplots(4, 8, figsize=(12, 6))

    for i, ax in enumerate(axes.flat):
        ax.imshow(
            display_weights[i],
            interpolation="nearest"
        )

        ax.set_title(f"Filter {i}")
        ax.axis("off")

    plt.tight_layout()

    plt.savefig(
        f"artifacts/{name}_kernels.png",
        dpi=150
    )

    plt.show()


@torch.inference_mode()
def extract_feature_maps(model, image):

    model.eval()

    device = next(model.parameters()).device

    x = image.unsqueeze(0).to(device)

    activations = {}

    for i, layer in enumerate(model.features):

        x = layer(x)

        if i in (1, 4, 7):
            activations[i] = x.detach().cpu()[0]

    return activations


def plot_feature_maps(model, image, name):

    activations = extract_feature_maps(model, image)

    for layer_index, maps in activations.items():

        num_maps = maps.shape[0]

        cols = 8
        rows = math.ceil(num_maps / cols)

        fig, axes = plt.subplots(
            rows, cols,
            figsize=(cols * 2, rows * 2)
        )

        vmax = maps.max().item()
        vmax = max(vmax, 1e-8)

        for i, ax in enumerate(axes.flat):

            ax.imshow(
                maps[i],
                cmap="viridis",
                vmin=0,
                vmax=vmax
            )

            ax.set_title(f"Channel {i}")
            ax.axis("off")

        fig.suptitle(
            f"Feature stage {layer_index // 3 + 1}"
        )

        plt.tight_layout()

        plt.savefig(
            f"artifacts/{name}_stage_{layer_index}.png",
            dpi=150
        )

        plt.show()


@torch.inference_mode()
def strongest_first_layer_responses(
    model,
    dataset,
    channel,
    sample_count=500,
    top_k=9
):
    model.eval()

    device = next(model.parameters()).device

    results = []

    for i in range(min(sample_count, len(dataset))):

        image, label = dataset[i]

        feature_map = model.features[:2](
            image.unsqueeze(0).to(device)
        )[0, channel]

        score, index = feature_map.flatten().max(dim=0)

        width = feature_map.shape[1]

        row, col = divmod(index.item(), width)

        results.append({
            "index": i,
            "score": score.item(),
            "row": row,
            "col": col,
            "label": label
        })

    return sorted(
        results,
        key=lambda r: r["score"],
        reverse=True
    )[:top_k]


def visualize_filter_activations(
    model,
    dataset,
    channel,
    classes
):
    results = strongest_first_layer_responses(
        model,
        dataset,
        channel=channel
    )

    fig, axes = plt.subplots(3, 3, figsize=(9, 9))

    for ax in axes.flat:
        ax.axis("off")

    for ax, result in zip(axes.flat, results):

        image, label = dataset[result["index"]]

        ax.imshow(denormalize(image))

        row = result["row"]
        col = result["col"]

        rectangle = Rectangle(
            (col - 1.5, row - 1.5),
            width=3,
            height=3,
            edgecolor="red",
            facecolor="none",
            linewidth=2
        )

        ax.add_patch(rectangle)

        ax.set_title(
            f"{classes[label]}\n"
            f"Score: {result['score']:.3f}"
        )

    fig.suptitle(f"Strongest responses — Filter {channel}")

    plt.tight_layout()

    plt.savefig(
        f"artifacts/filter_{channel}_responses.png",
        dpi=150
    )

    plt.show()


def denormalize(image):
    image = image.detach().cpu()

    mean = torch.as_tensor(MEAN).reshape(-1, 1, 1)
    std = torch.as_tensor(STD).reshape(-1, 1, 1)

    image = image * std + mean

    return image.clamp(0, 1).permute(1, 2, 0)


def plot_errors(
    dataset,
    targets,
    predictions,
    probs,
    classes,
    count=25
):
    incorrect = np.flatnonzero(
        targets != predictions
    )

    incorrect = sorted(
        incorrect,
        key=lambda i: probs[i, predictions[i]],
        reverse=True
    )

    fig, axes = plt.subplots(5, 5, figsize=(12, 13))

    for ax in axes.flat:
        ax.axis("off")

    for ax, i in zip(axes.flat, incorrect[:count]):

        image, label = dataset[i]

        predicted = predictions[i]
        confidence = probs[i, predicted]

        ax.imshow(denormalize(image))

        ax.set_title(
            f"Actual: {classes[label]}\n"
            f"Predicted: {classes[predicted]}\n"
            f"Confidence: {confidence:.1%}",
            fontsize=9
        )

    fig.suptitle("Most confident misclassifications")

    plt.tight_layout()

    plt.savefig(
        "artifacts/misclassified_images.png",
        dpi=150
    )

    plt.show()
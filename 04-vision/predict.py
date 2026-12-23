import argparse

import torch

from PIL import Image
from torchvision import transforms

from evaluate import load_model


@torch.inference_mode()
def predict(model, image_path, checkpoint, top_k=3):

    device = next(model.parameters()).device

    transform = transforms.Compose([
        transforms.Resize((32, 32), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(
            checkpoint["mean"],
            checkpoint["std"]
        )
    ])

    image = Image.open(image_path).convert("RGB")

    x = transform(image).unsqueeze(0).to(device)

    logits = model(x)

    probabilities = torch.softmax(
        logits, dim=1
    )[0]

    scores, indices = probabilities.topk(top_k)

    classes = checkpoint["classes"]

    for score, index in zip(scores, indices):
        print(
            f"{classes[index.item()]:12s} "
            f"{score.item():.2%}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("image")
    parser.add_argument(
        "--checkpoint",
        default="artifacts/augmented_best.pt"
    )

    args = parser.parse_args()

    model, checkpoint = load_model(args.checkpoint)

    predict(model, args.image, checkpoint)
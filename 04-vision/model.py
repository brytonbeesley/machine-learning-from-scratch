import torch
from torch import nn


class ImageCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


class DenseClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 32 * 32, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.network(x)


class AveragePoolCNN(ImageCNN):

    def __init__(self):
        super().__init__()

        for i in (2, 5, 8):
            self.features[i] = nn.AvgPool2d(
                kernel_size=2,
                stride=2
            )


if __name__ == "__main__":
    model = ImageCNN()

    x = torch.randn(2, 3, 32, 32)

    print("Input:", x.shape)

    for layer in model.features:
        x = layer(x)

        print(
            layer.__class__.__name__,
            tuple(x.shape)
        )

    for layer in model.classifier:
        x = layer(x)

        print(
            layer.__class__.__name__,
            tuple(x.shape)
        )

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Parameters:", parameter_count)

    assert x.shape == (2, 10)
    assert parameter_count == 356810
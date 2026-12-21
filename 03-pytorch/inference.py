import torch

from model import QuadraticNetwork


device = torch.device("cpu")

model = QuadraticNetwork()

state_dict = torch.load(
    "model_mps_float32.pt",
    map_location=device,
    weights_only=True
)

model.load_state_dict(state_dict)

model.to(device)
model.eval()

x = torch.tensor([
    [-2.5],
    [-1.0],
    [0.0],
    [1.0],
    [2.5]
], dtype=torch.float32)

with torch.no_grad():
    predictions = model(x)

for input_value, prediction in zip(x, predictions):

    actual = input_value.item() ** 2

    print(
        f"x={input_value.item():6.2f} "
        f"prediction={prediction.item():8.4f} "
        f"true={actual:8.4f}"
    )
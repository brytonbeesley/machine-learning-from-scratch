import torch
import matplotlib.pyplot as plt

from model import QuadraticNetwork


# ---------------------------------------------------------
# RESTORE TRAINED MODEL
# ---------------------------------------------------------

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

dtype = next(model.parameters()).dtype


# ---------------------------------------------------------
# GENERATE INPUT VALUES
# ---------------------------------------------------------

x = torch.linspace(
    -3, 3, 500,
    device=device,
    dtype=dtype
).reshape(-1, 1)


# ---------------------------------------------------------
# COMPUTE HIDDEN NEURON ACTIVATIONS
# ---------------------------------------------------------

with torch.no_grad():

    z1 = model.hidden(x)
    a1 = torch.tanh(z1)


# ---------------------------------------------------------
# CONVERT TENSORS TO NUMPY ARRAYS
# ---------------------------------------------------------

x_plot = x.cpu().numpy().flatten()
a1_plot = a1.cpu().numpy()

print("x_plot:", x_plot.shape)
print("a1_plot:", a1_plot.shape)


# ---------------------------------------------------------
# VISUALIZE HIDDEN NEURON ACTIVATIONS
# ---------------------------------------------------------

plt.figure(figsize=(12, 6))

for i in range(a1_plot.shape[1]):

    plt.plot(
        x_plot,
        a1_plot[:, i],
        label=f"Neuron {i + 1}"
    )

plt.xlabel("Input x")
plt.ylabel("Activation")
plt.title("Learned Hidden Neuron Activations")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
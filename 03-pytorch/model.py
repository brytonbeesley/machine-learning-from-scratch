import torch
from torch import nn


class QuadraticNetwork(nn.Module):

    def __init__(self, hidden_size=8):
        super().__init__()

        self.hidden = nn.Linear(1, hidden_size)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x):
        z1 = self.hidden(x)
        a1 = torch.tanh(z1)
        predictions = self.output(a1)

        return predictions

    def load_numpy_parameters(self, parameters):
        W1, b1, W2, b2 = parameters

        with torch.no_grad():
            self.hidden.weight.copy_(
                torch.from_numpy(W1.T)
            )

            self.hidden.bias.copy_(
                torch.from_numpy(b1.reshape(-1))
            )

            self.output.weight.copy_(
                torch.from_numpy(W2.T)
            )

            self.output.bias.copy_(
                torch.from_numpy(b2.reshape(-1))
            )


class DeeperNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.hidden1 = nn.Linear(1, 8)
        self.hidden2 = nn.Linear(8, 8)
        self.output = nn.Linear(8, 1)

    def forward(self, x):

        x = torch.tanh(self.hidden1(x))
        x = torch.tanh(self.hidden2(x))

        return self.output(x)

    def load_numpy_parameters(self, parameters):
        W1, b1, W2, b2 = parameters

        with torch.no_grad():
            self.hidden1.weight.copy_(
                torch.from_numpy(W1.T)
            )

            self.hidden1.bias.copy_(
                torch.from_numpy(b1.reshape(-1))
            )

            self.output.weight.copy_(
                torch.from_numpy(W2.T)
            )

            self.output.bias.copy_(
                torch.from_numpy(b2.reshape(-1))
            )

            self.hidden2.weight.copy_(
                torch.from_numpy(W1.T)
            )

            self.hidden2.bias.copy_(
                torch.from_numpy(b1.reshape(-1))
            )

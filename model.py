"""Nodes CNN: 1D adaptation of the LeNet-5 layout."""
import torch
from torch import nn

class NodesCNN(nn.Module):
    def __init__(self, in_channels=5, window=32):
        super().__init__()
        assert window == 32, "layer sizes assume a 32-bar window"
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 6, 5), nn.Tanh(),   # C1: 6 x 28
            nn.AvgPool1d(2),                           # S2: 6 x 14
            nn.Conv1d(6, 16, 5), nn.Tanh(),            # C3: 16 x 10
            nn.AvgPool1d(2),                           # S4: 16 x 5
            nn.Conv1d(16, 120, 5), nn.Tanh(),          # C5: 120 x 1
            nn.Flatten(),
            nn.Linear(120, 84), nn.Tanh(),             # F6
            nn.Linear(84, 2),                          # logits: down, up
        )

    def forward(self, x):
        return self.net(x)

if __name__ == "__main__":
    m = NodesCNN()
    n = sum(p.numel() for p in m.parameters())
    assert n == 20706, n
    print(m(torch.randn(4, 5, 32)).shape, n)

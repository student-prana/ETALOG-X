"""Neural network used by the MAML classifier."""

import torch
from torch import nn


class LogAnomalyMLP(nn.Module):
    def __init__(self, input_size, hidden_size=128, dropout=0.20):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 2)
        )

    def forward(self, x):
        return self.network(x)

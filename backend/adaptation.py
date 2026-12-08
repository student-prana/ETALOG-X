"""Few-shot adaptation for a held-out target domain."""

import copy
import numpy as np
import torch
import torch.nn.functional as F


def adapt_to_target(model, x_support, y_support, steps=30, learning_rate=0.005, device=None):
    """Fine-tune a copy of the meta-trained initialization on labelled target support data."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    adapted = copy.deepcopy(model).to(device)
    x = torch.tensor(np.asarray(x_support), dtype=torch.float32, device=device)
    y = torch.tensor(np.asarray(y_support), dtype=torch.long, device=device)

    if len(x) == 0 or len(np.unique(np.asarray(y_support))) < 2:
        raise ValueError("Target support set must contain both Normal and Anomaly examples.")

    optimizer = torch.optim.SGD(adapted.parameters(), lr=learning_rate)
    adapted.train()
    for _ in range(steps):
        optimizer.zero_grad()
        loss = F.cross_entropy(adapted(x), y)
        loss.backward()
        optimizer.step()
    adapted.eval()
    return adapted

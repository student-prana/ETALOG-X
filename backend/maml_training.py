"""Second-order MAML training across source log domains.

Each domain is treated as a separate task. For every task, the model first
adapts on a support set (inner loop), then the query loss updates the shared
initialization (outer loop).
"""

import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call


def _sample_support_query(x, y, support_size, query_size, rng):
    """Sample balanced support/query rows where possible."""
    class_indices = [np.where(y == cls)[0] for cls in (0, 1)]
    if any(len(indices) < 2 for indices in class_indices):
        raise ValueError("Each training domain needs at least two examples per class.")

    support_indices, query_indices = [], []
    per_class_support = max(1, support_size // 2)
    for indices in class_indices:
        shuffled = rng.permutation(indices)
        take = min(per_class_support, len(shuffled) - 1)
        support_indices.extend(shuffled[:take].tolist())
        query_indices.extend(shuffled[take:].tolist())

    # Fill query set with additional rows if desired and available.
    query_indices = list(dict.fromkeys(query_indices))
    if not query_indices:
        raise ValueError("Not enough examples to create a query set.")

    return (
        torch.tensor(x[support_indices], dtype=torch.float32),
        torch.tensor(y[support_indices], dtype=torch.long),
        torch.tensor(x[query_indices], dtype=torch.float32),
        torch.tensor(y[query_indices], dtype=torch.long),
    )


def meta_train(
    model,
    domain_arrays,
    meta_iterations=300,
    inner_lr=0.01,
    outer_lr=0.001,
    support_size=10,
    tasks_per_iteration=3,
    device=None
):
    """Train MAML model. domain_arrays maps domain -> (X_numpy, y_numpy)."""
    if len(domain_arrays) < 2:
        raise ValueError("MAML needs at least two source domains for cross-domain training.")

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=outer_lr)
    rng = np.random.default_rng(42)
    domain_names = list(domain_arrays.keys())
    history = []

    usable = {}
    for domain, (x, y) in domain_arrays.items():
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)
        if len(np.unique(y)) < 2:
            continue
        usable[domain] = (x, y)
    if len(usable) < 2:
        raise ValueError("At least two source domains must each contain Normal and Anomaly labels.")

    for iteration in range(meta_iterations):
        chosen = random.sample(list(usable.keys()), k=min(tasks_per_iteration, len(usable)))
        optimizer.zero_grad()
        query_losses = []

        for domain in chosen:
            x_np, y_np = usable[domain]
            sx, sy, qx, qy = _sample_support_query(
                x_np, y_np, support_size, None, rng
            )
            sx, sy = sx.to(device), sy.to(device)
            qx, qy = qx.to(device), qy.to(device)

            # Start each task from the same current meta-initialization.
            fast_weights = {name: param for name, param in model.named_parameters()}
            support_logits = functional_call(model, fast_weights, (sx,))
            support_loss = F.cross_entropy(support_logits, sy)

            grads = torch.autograd.grad(
                support_loss,
                tuple(fast_weights.values()),
                create_graph=True
            )
            fast_weights = {
                name: param - inner_lr * grad
                for (name, param), grad in zip(fast_weights.items(), grads)
            }

            query_logits = functional_call(model, fast_weights, (qx,))
            query_losses.append(F.cross_entropy(query_logits, qy))

        meta_loss = torch.stack(query_losses).mean()
        meta_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        history.append(float(meta_loss.detach().cpu()))

    return model, history

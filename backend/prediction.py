"""Prediction and evaluation utilities."""

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


def predict(model, vectorizer, messages, threshold=0.5, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    x = vectorizer.transform([str(m) for m in messages]).toarray()
    x_tensor = torch.tensor(x, dtype=torch.float32, device=device)
    model = model.to(device)
    model.eval()
    with torch.no_grad():
        probabilities = torch.softmax(model(x_tensor), dim=1)[:, 1].cpu().numpy()
    labels = (probabilities >= threshold).astype(int)
    return [
        {
            "Prediction": "Anomaly" if label == 1 else "Normal",
            "Confidence": float(prob),
            "Anomaly Score": float(prob)
        }
        for label, prob in zip(labels, probabilities)
    ]


def calculate_metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist()
    }

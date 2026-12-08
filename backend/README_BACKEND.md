# ETALOG-X Backend Guide

## What this backend does
1. Reads a labelled CSV file.
2. Cleans log text and converts labels into `0 = Normal`, `1 = Anomaly`.
3. Fits TF-IDF using source/meta-training domains only.
4. Trains a PyTorch MAML classifier across multiple source domains.
5. Saves the meta-trained model and TF-IDF vectorizer in `artifacts/`.
6. Adapts a copy of the model to a held-out target domain using a small labelled support set.
7. Predicts Normal/Anomaly and calculates accuracy, precision, recall, F1-score.

## Required CSV columns
The backend must be given labelled examples. It recognizes these message-column names:
- `Log Message`, `Content`, `message`, `log`, `EventTemplate`

Domain column (one of):
- `Domain`, `domain`, `Dataset`, `dataset`

Label column (one of):
- `Label`, `label`, `Anomaly`, `anomaly`, `Prediction`, `prediction`, `Status`, `status`

Example:
```csv
Domain,Log Message,Label
HDFS,Block received successfully,Normal
HDFS,Connection closed normally,Normal
HDFS,Disk failure detected,Anomaly
BGL,Heartbeat received,Normal
BGL,Node crashed unexpectedly,Anomaly
OpenStack,Authentication successful,Normal
OpenStack,Service failure reported,Anomaly
```

The real LogHub raw files are not all in this exact labelled format. They may need dataset-specific parsing and label mapping first. Do not treat arbitrary unlabelled logs as supervised training data.

## Important experiment design
- Keep the target domain out of `training_domains`.
- Use at least two source domains, each containing both classes.
- The vectorizer is fitted only on source domains to avoid target-domain feature leakage.
- For a meaningful experiment, reserve target-domain labelled rows for support and separate evaluation.
- The provided MAML implementation uses differentiable inner updates (`create_graph=True`) for second-order MAML. It is a teaching/research baseline, not a claim of state-of-the-art performance.
- Start with a few hundred iterations and small datasets. Full LogHub datasets can require substantial memory/time because TF-IDF vectors are converted to dense arrays for the neural network.

## Call it from Streamlit
```python
from backend.pipeline import train_from_csv, adapt_target_from_csv, predict_messages

result = train_from_csv(
    uploaded_file=uploaded_csv,
    target_domain="OpenStack",
    training_domains=["HDFS", "BGL", "Thunderbird"],
    meta_iterations=200,
    support_size=10
)
print(result["history"][-1])

adaptation = adapt_target_from_csv(
    uploaded_file=uploaded_csv,
    target_domain="OpenStack",
    support_size=10,
    steps=30
)
print(adaptation["metrics"])

predictions = predict_messages(["Disk failure detected"], adapted_domain="OpenStack")
print(predictions)
```

## Notes
- A model trained on a CSV containing synthetic/demo labels is only a software demonstration.
- Validate label quality and dataset-specific parsing before reporting scientific results.
- Accuracy alone is not sufficient for imbalanced anomaly datasets; report precision, recall, F1, and confusion matrix.

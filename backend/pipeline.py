"""High-level functions used by the Streamlit frontend."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch

from .preprocessing import load_and_clean_csv
from .feature_extraction import fit_vectorizer, transform_texts
from .maml_model import LogAnomalyMLP
from .maml_training import meta_train
from .adaptation import adapt_to_target
from .prediction import predict, calculate_metrics

ARTIFACT_DIR = Path("artifacts")
ARTIFACT_DIR.mkdir(exist_ok=True)


def train_from_csv(
    uploaded_file,
    target_domain,
    training_domains,
    meta_iterations=300,
    inner_lr=0.01,
    outer_lr=0.001,
    support_size=10,
    hidden_size=128
):
    """Train MAML from a labelled CSV and save model/vectorizer artifacts."""
    df = load_and_clean_csv(uploaded_file)
    training_domains = [d for d in training_domains if d != target_domain]
    if len(training_domains) < 2:
        raise ValueError("Select at least two source domains, excluding the target domain.")

    source = df[df["Domain"].isin(training_domains)].copy()
    target = df[df["Domain"] == target_domain].copy()
    if source.empty:
        raise ValueError("No rows found for the selected source domains.")
    if target.empty:
        raise ValueError(f"No rows found for target domain '{target_domain}'.")

    vectorizer, _ = fit_vectorizer(source["Log Message"].tolist())
    domain_arrays = {}
    for domain in training_domains:
        part = source[source["Domain"] == domain]
        if part["Label"].nunique() < 2:
            continue
        x = transform_texts(vectorizer, part["Log Message"].tolist())
        y = part["Label"].to_numpy(dtype=np.int64)
        domain_arrays[domain] = (x, y)

    if len(domain_arrays) < 2:
        raise ValueError("At least two selected source domains need both classes.")

    input_size = len(vectorizer.get_feature_names_out())
    model = LogAnomalyMLP(input_size=input_size, hidden_size=hidden_size)
    model, history = meta_train(
        model,
        domain_arrays,
        meta_iterations=int(meta_iterations),
        inner_lr=float(inner_lr),
        outer_lr=float(outer_lr),
        support_size=int(support_size)
    )

    model_path = ARTIFACT_DIR / "maml_model.pt"
    vectorizer_path = ARTIFACT_DIR / "tfidf_vectorizer.joblib"
    torch.save({
        "model_state_dict": model.state_dict(),
        "input_size": input_size,
        "hidden_size": hidden_size,
        "target_domain": target_domain,
        "training_domains": training_domains
    }, model_path)
    joblib.dump(vectorizer, vectorizer_path)

    return {
        "model": model,
        "vectorizer": vectorizer,
        "history": history,
        "source_rows": len(source),
        "target_rows": len(target),
        "model_path": str(model_path),
        "vectorizer_path": str(vectorizer_path)
    }


def load_saved_model():
    model_path = ARTIFACT_DIR / "maml_model.pt"
    vectorizer_path = ARTIFACT_DIR / "tfidf_vectorizer.joblib"
    if not model_path.exists() or not vectorizer_path.exists():
        raise FileNotFoundError("No trained model found. Train the model first.")
    checkpoint = torch.load(model_path, map_location="cpu")
    model = LogAnomalyMLP(
        input_size=checkpoint["input_size"],
        hidden_size=checkpoint["hidden_size"]
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer, checkpoint


def adapt_target_from_csv(uploaded_file, target_domain, support_size=10, steps=30):
    """Adapt the saved meta-model using a small labelled support sample from target domain."""
    df = load_and_clean_csv(uploaded_file)
    target = df[df["Domain"] == target_domain].copy()
    if target.empty:
        raise ValueError(f"No rows found for target domain '{target_domain}'.")
    model, vectorizer, checkpoint = load_saved_model()
    if target["Label"].nunique() < 2:
        raise ValueError("Target data must contain both Normal and Anomaly labels for adaptation.")

    # Select a small balanced support set; keep the remaining target rows for evaluation.
    support_parts = []
    for label in (0, 1):
        part = target[target["Label"] == label]
        support_parts.append(part.sample(n=min(max(1, support_size // 2), len(part)), random_state=42))
    support = pd.concat(support_parts).drop_duplicates()
    evaluation = target.drop(index=support.index)

    x_support = transform_texts(vectorizer, support["Log Message"].tolist())
    y_support = support["Label"].to_numpy(dtype=np.int64)
    adapted = adapt_to_target(model, x_support, y_support, steps=steps)

    if evaluation.empty:
        metrics = None
        scored = pd.DataFrame()
    else:
        results = predict(adapted, vectorizer, evaluation["Log Message"].tolist())
        scored = evaluation.copy()
        scored["Prediction"] = [r["Prediction"] for r in results]
        scored["Confidence"] = [r["Confidence"] for r in results]
        y_pred = [1 if r["Prediction"] == "Anomaly" else 0 for r in results]
        metrics = calculate_metrics(scored["Label"].to_numpy(), y_pred)

    adapted_path = ARTIFACT_DIR / f"adapted_{target_domain.lower()}.pt"
    torch.save(adapted.state_dict(), adapted_path)
    return {"adapted_model": adapted, "metrics": metrics, "scored": scored, "support_rows": len(support)}


def predict_messages(messages, adapted_domain=None, threshold=0.5):
    if adapted_domain:
        model, vectorizer, _ = load_saved_model()
        adapted_path = ARTIFACT_DIR / f"adapted_{adapted_domain.lower()}.pt"
        if adapted_path.exists():
            model.load_state_dict(torch.load(adapted_path, map_location="cpu"))
    else:
        model, vectorizer, _ = load_saved_model()
    return predict(model, vectorizer, messages, threshold=threshold)

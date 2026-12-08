"""Log dataset loading, validation, and cleaning."""

from pathlib import Path
import pandas as pd

MESSAGE_CANDIDATES = ["Log Message", "Content", "message", "log", "EventTemplate"]
DOMAIN_CANDIDATES = ["Domain", "domain", "Dataset", "dataset"]
LABEL_CANDIDATES = ["Label", "label", "Anomaly", "anomaly", "Prediction", "prediction", "Status", "status"]


def _find_column(columns, candidates):
    lookup = {str(c).strip().lower(): c for c in columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    return None


def normalize_label(value):
    """Convert common binary labels to 0=Normal and 1=Anomaly."""
    text = str(value).strip().lower()
    normal_values = {"0", "normal", "benign", "false", "no", "non-anomaly", "non anomaly"}
    anomaly_values = {"1", "anomaly", "abnormal", "true", "yes", "attack", "failure"}
    if text in normal_values:
        return 0
    if text in anomaly_values:
        return 1
    return None


def load_and_clean_csv(file_or_path):
    """Load a CSV and return a standard dataframe with Domain, Log Message, Label."""
    if hasattr(file_or_path, "seek"):
        file_or_path.seek(0)
    df = pd.read_csv(file_or_path)
    if df.empty:
        raise ValueError("The uploaded CSV has no rows.")

    message_col = _find_column(df.columns, MESSAGE_CANDIDATES)
    domain_col = _find_column(df.columns, DOMAIN_CANDIDATES)
    label_col = _find_column(df.columns, LABEL_CANDIDATES)

    if message_col is None:
        raise ValueError(
            "Could not find a log-message column. Use one of: "
            + ", ".join(MESSAGE_CANDIDATES)
        )
    if label_col is None:
        raise ValueError(
            "Could not find a labelled target column. Add Label or Prediction "
            "with Normal/Anomaly values before training."
        )

    result = pd.DataFrame()
    result["Log Message"] = df[message_col].fillna("").astype(str).str.strip()
    result["Domain"] = (
        df[domain_col].fillna("Unknown").astype(str).str.strip()
        if domain_col is not None else "Unknown"
    )
    result["Label"] = df[label_col].map(normalize_label)

    result = result[result["Log Message"].str.len() > 0]
    result = result.dropna(subset=["Label"]).copy()
    result["Label"] = result["Label"].astype(int)

    if result.empty:
        raise ValueError("No usable rows remain. Check log messages and binary labels.")
    if result["Label"].nunique() < 2:
        raise ValueError("The dataset must contain both Normal and Anomaly examples.")
    return result.reset_index(drop=True)


def load_csv_path(path):
    return load_and_clean_csv(Path(path))

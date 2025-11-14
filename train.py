import argparse
import os
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


DEFAULT_DATA_PATH = os.path.join("data", "sms_spam.csv")
DEFAULT_MODEL_PATH = os.path.join("models", "sms_spam_pipeline.joblib")
DEFAULT_METRICS_PATH = os.path.join("models", "metrics.txt")


def read_dataset(path: str) -> pd.DataFrame:
    """
    Read dataset CSV and normalize to columns: 'label' (spam/ham) and 'message' (text).

    Supports common Kaggle/UC Irvine SMS Spam datasets with variants like:
    - columns ['v1', 'v2']
    - columns ['label', 'message']
    - columns with different casing
    """
    df = pd.read_csv(path, encoding="latin1")

    # Try to find label and message columns among common variants
    col_map = {c.lower(): c for c in df.columns}
    label_col = None
    message_col = None

    # Common possibilities
    for cand in ["label", "category", "v1", "spam", "class"]:
        if cand in col_map:
            label_col = col_map[cand]
            break
    for cand in ["message", "text", "sms", "v2"]:
        if cand in col_map:
            message_col = col_map[cand]
            break

    if label_col is None or message_col is None:
        raise ValueError(
            f"Could not infer label/message columns from {df.columns.tolist()}. "
            "Expected something like ['label','message'] or ['v1','v2']."
        )

    df = df[[label_col, message_col]].rename(columns={label_col: "label", message_col: "message"})
    df = df.dropna(subset=["label", "message"]).copy()

    # Normalize labels to 'spam' / 'ham'
    def norm_label(x: str) -> str:
        s = str(x).strip().lower()
        if s in {"spam", "1", "bad"}:
            return "spam"
        if s in {"ham", "0", "good", "not_spam", "legit", "normal"}:
            return "ham"
        # Fallback: if unknown, keep original but lowercased
        return s

    df["label"] = df["label"].map(norm_label)

    # Keep only spam/ham rows if any others present
    df = df[df["label"].isin(["spam", "ham"])].copy()

    # Basic cleanup on message
    df["message"] = (
        df["message"]
        .astype(str)
        .str.replace("\r", " ", regex=False)
        .str.replace("\n", " ", regex=False)
        .str.strip()
    )

    if len(df) == 0:
        raise ValueError("No valid rows after cleaning. Check your dataset format.")

    return df


def build_pipeline() -> Pipeline:
    """
    Build a simple and strong baseline text classification pipeline:
    TfidfVectorizer + LogisticRegression.
    """
    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    strip_accents="unicode",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    solver="liblinear",
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )
    return pipeline


def train_and_evaluate(df: pd.DataFrame, model_path: str, metrics_path: str) -> Tuple[Pipeline, str]:
    X = df["message"].values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, labels=["ham", "spam"])  # rows/cols order
    report = classification_report(y_test, y_pred, digits=4)

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(pipeline, model_path)

    metrics_txt = []
    metrics_txt.append("SMS Spam Classifier - Evaluation\n")
    metrics_txt.append(f"Samples: train={len(X_train)}, test={len(X_test)}\n")
    metrics_txt.append(f"Accuracy: {acc:.4f}\n\n")
    metrics_txt.append("Confusion Matrix (rows:true [ham, spam], cols:pred):\n")
    metrics_txt.append(str(cm))
    metrics_txt.append("\n\nClassification Report:\n")
    metrics_txt.append(report)

    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("\n".join(metrics_txt))

    return pipeline, "\n".join(metrics_txt)


def main():
    parser = argparse.ArgumentParser(description="Train an SMS Spam classifier.")
    parser.add_argument(
        "--data-path",
        type=str,
        default=DEFAULT_DATA_PATH,
        help="Path to CSV dataset. Should have 'label' and 'message' columns or 'v1' and 'v2'.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=DEFAULT_MODEL_PATH,
        help="Where to save the trained pipeline.",
    )
    parser.add_argument(
        "--metrics-path",
        type=str,
        default=DEFAULT_METRICS_PATH,
        help="Where to save evaluation metrics.",
    )

    args = parser.parse_args()

    if not os.path.exists(args.data_path):
        raise FileNotFoundError(
            f"Dataset not found at {args.data_path}. Place your Kaggle CSV there or pass --data-path."
        )

    print(f"Loading dataset from: {args.data_path}")
    df = read_dataset(args.data_path)
    print(f"Loaded {len(df)} rows. Example:\n", df.head(3))

    print("\nTraining model...")
    pipeline, metrics_txt = train_and_evaluate(df, args.model_path, args.metrics_path)

    print("\nTraining complete.")
    print(f"Model saved to: {args.model_path}")
    print(f"Metrics saved to: {args.metrics_path}")
    print("\nSummary:\n")
    print(metrics_txt)


if __name__ == "__main__":
    main()

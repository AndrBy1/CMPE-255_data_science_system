"""Evaluation helpers with an explicit train/hold-out boundary."""

from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split


def split_holdout(X: pd.DataFrame, y: pd.Series, random_state: int = 42, test_size: float = 0.2):
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def evaluate_holdout(pipeline: Any, X_holdout: pd.DataFrame, y_holdout: pd.Series) -> dict[str, float]:
    predictions = pipeline.predict(X_holdout)
    return {
        "accuracy": float(accuracy_score(y_holdout, predictions)),
        "f1": float(f1_score(y_holdout, predictions, average="weighted")),
    }

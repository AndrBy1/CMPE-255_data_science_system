"""Dataset loading and lightweight schema inference."""

from pathlib import Path

import pandas as pd


def load_csv(path: str | Path, target: str) -> tuple[pd.DataFrame, pd.Series]:
    """Load a CSV and separate its target without modifying the source frame."""
    frame = pd.read_csv(path)
    if target not in frame.columns:
        raise ValueError(f"Target column {target!r} is not present in {path}")
    return frame.drop(columns=[target]), frame[target].copy()


def infer_feature_types(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return numeric and categorical columns using pandas dtypes."""
    numeric = frame.select_dtypes(include="number").columns.tolist()
    categorical = [column for column in frame.columns if column not in numeric]
    return numeric, categorical

"""Typed state shared by LangGraph nodes."""

from __future__ import annotations

from typing import Any, TypedDict

import pandas as pd


class DataScienceState(TypedDict, total=False):
    csv_path: str
    target: str
    random_state: int
    task: str
    plan: list[str]
    profile: dict[str, Any]
    dataframe: pd.DataFrame
    feature_names: list[str]
    numeric_features: list[str]
    categorical_features: list[str]
    X_train: pd.DataFrame
    X_holdout: pd.DataFrame
    y_train: pd.Series
    y_holdout: pd.Series
    pipeline: Any
    selection_summary: dict[str, Any]
    metrics: dict[str, float]
    errors: list[str]

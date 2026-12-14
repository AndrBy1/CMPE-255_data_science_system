"""Typed state shared by LangGraph nodes."""

from __future__ import annotations

from typing import Any, TypedDict

import pandas as pd


class DataScienceState(TypedDict, total=False):
    csv_path: str
    target: str
    random_state: int
    task: str
    dataset_config: Any
    plan: list[str]
    plan_source: str
    planner_message: str | None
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
    diagnostics: dict[str, Any]
    critique: dict[str, Any]
    errors: list[str]

"""Leakage-resistant sklearn building blocks."""

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedKFold


@dataclass(frozen=True)
class SelectionResult:
    pipeline: Pipeline
    best_params: dict[str, Any]
    cv_score: float
    n_training_rows: int


def build_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("one_hot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ], remainder="drop")


def select_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    numeric: list[str],
    categorical: list[str],
    random_state: int = 42,
) -> SelectionResult:
    """Select a model using training rows only; hold-out data is not accepted here."""
    pipeline = Pipeline([
        ("preprocess", build_preprocessor(numeric, categorical)),
        ("model", LogisticRegression(max_iter=1000, random_state=random_state)),
    ])
    search = GridSearchCV(
        pipeline,
        {"model__C": [0.1, 1.0, 10.0]},
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state),
        scoring="accuracy",
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)
    return SelectionResult(search.best_estimator_, search.best_params_, float(search.best_score_), len(X_train))

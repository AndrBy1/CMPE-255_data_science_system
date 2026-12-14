"""Leakage-resistant sklearn building blocks."""

from dataclasses import dataclass
from inspect import signature
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier


@dataclass(frozen=True)
class SelectionResult:
    pipeline: Pipeline
    best_params: dict[str, Any]
    cv_score: float
    n_training_rows: int
    model_name: str
    candidate_scores: dict[str, float]


def _logistic_supports_alpha() -> bool:
    """Detect the sklearn API without requiring a specific sklearn version."""
    return "alpha" in signature(LogisticRegression).parameters


def _make_logistic(random_state: int) -> LogisticRegression:
    kwargs = {"max_iter": 1000, "random_state": random_state}
    if _logistic_supports_alpha():
        # sklearn >= 1.10: explicitly use the replacement parameter so the
        # deprecated C parameter is never selected implicitly or explicitly.
        kwargs["alpha"] = 1.0
    return LogisticRegression(**kwargs)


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
    """Select among baseline classifiers using training rows only.

    Every candidate owns the same preprocessing step inside its pipeline. The
    hold-out set is deliberately not part of this function's contract.
    """
    preprocessor = build_preprocessor(numeric, categorical)
    pipeline = Pipeline([
        ("preprocess", preprocessor),
        ("model", _make_logistic(random_state)),
    ])
    logistic = _make_logistic(random_state)
    forest = RandomForestClassifier(n_estimators=150, random_state=random_state, n_jobs=-1)
    if _logistic_supports_alpha():
        # Preserve the old C grid [0.1, 1.0, 10.0] exactly via alpha = 1 / C.
        logistic_grid = {"model": [logistic], "model__alpha": [10.0, 1.0, 0.1]}
    else:
        logistic_grid = {"model": [logistic], "model__C": [0.1, 1.0, 10.0]}
    search = GridSearchCV(
        pipeline,
        [
            logistic_grid,
            {"model": [forest], "model__max_depth": [None, 8]},
        ],
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state),
        scoring="accuracy",
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)
    candidate_scores: dict[str, float] = {}
    for params, score in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"]):
        name = type(params["model"]).__name__
        candidate_scores[name] = max(candidate_scores.get(name, float("-inf")), float(score))
    return SelectionResult(
        search.best_estimator_,
        search.best_params_,
        float(search.best_score_),
        len(X_train),
        type(search.best_estimator_.named_steps["model"]).__name__,
        candidate_scores,
    )

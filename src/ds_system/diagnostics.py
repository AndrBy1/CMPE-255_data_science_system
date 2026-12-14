"""Post-evaluation diagnostics and a small deterministic quality critic."""

from typing import Any

import pandas as pd
from sklearn.metrics import confusion_matrix


def classification_diagnostics(pipeline: Any, X_holdout: pd.DataFrame, y_holdout: pd.Series) -> dict:
    """Compute diagnostics from the hold-out set after model selection is complete."""
    predictions = pipeline.predict(X_holdout)
    labels = sorted(set(y_holdout.tolist()) | set(predictions.tolist()), key=str)
    return {
        "holdout_rows": int(len(y_holdout)),
        "actual_class_counts": {str(label): int((y_holdout == label).sum()) for label in labels},
        "predicted_class_counts": {str(label): int((predictions == label).sum()) for label in labels},
        "labels": [str(label) for label in labels],
        "confusion_matrix": confusion_matrix(y_holdout, predictions, labels=labels).tolist(),
    }


def critique_run(
    metrics: dict[str, float],
    diagnostics: dict,
    profile: dict,
) -> dict[str, object]:
    """Return an explicit, machine-readable quality verdict.

    This is intentionally conservative and deterministic. An LLM critic can
    later replace or augment it without changing the graph contract.
    """
    reasons: list[str] = []
    recommendations: list[str] = []
    if diagnostics["holdout_rows"] < 10:
        reasons.append("hold-out set is very small")
        recommendations.append("increase the dataset size before trusting the estimate")
    if metrics.get("accuracy", 0.0) < 0.55:
        reasons.append("hold-out accuracy is below the baseline threshold")
        recommendations.append("inspect features, class balance, and alternative models")
    if profile.get("missing"):
        recommendations.append("review missing-value patterns and imputation assumptions")

    if diagnostics["holdout_rows"] < 5:
        status = "stop"
    elif reasons:
        status = "fix-first"
    else:
        status = "go"
    return {"status": status, "reasons": reasons, "recommendations": recommendations}

"""Small, deterministic EDA utilities for a future EDA specialist agent."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def profile_frame(frame: pd.DataFrame) -> dict:
    """Return JSON-friendly structural facts without fitting or transforming data."""
    return {
        "rows": int(frame.shape[0]),
        "columns": int(frame.shape[1]),
        "dtypes": {name: str(dtype) for name, dtype in frame.dtypes.items()},
        "missing": {name: int(value) for name, value in frame.isna().sum().items() if value},
        "duplicate_rows": int(frame.duplicated().sum()),
    }


def save_numeric_distributions(frame: pd.DataFrame, output_path: str | Path) -> None:
    """Save a starter numeric-distribution chart; richer EDA remains a work item."""
    numeric = frame.select_dtypes(include="number")
    if numeric.empty:
        return
    axes = numeric.hist(figsize=(10, 6), bins=20)
    axes[0][0].figure.suptitle("Numeric feature distributions")
    sns.despine()
    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close("all")

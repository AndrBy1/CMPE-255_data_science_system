"""Dataset configuration, adapters, and lightweight schema inference."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DatasetConfig:
    """Everything required to load one supervised tabular dataset."""

    name: str = "titanic"
    path: str | Path | None = None
    target: str | None = None
    task: str = "binary_classification"
    test_size: float = 0.2
    random_state: int = 42
    planner_enabled: bool = False
    critic_enabled: bool = False
    ollama_model: str = "llama3.2:latest"

    def __post_init__(self) -> None:
        if self.task != "binary_classification":
            raise ValueError(f"Unsupported task {self.task!r}; only binary_classification is implemented")
        if not 0 < self.test_size < 1:
            raise ValueError("test_size must be between 0 and 1")

    def resolved_path(self) -> Path | None:
        if self.path is not None:
            return Path(self.path)
        defaults = {
            "titanic": PROJECT_ROOT / "Data_sets" / "titanic" / "train.csv",
            "adult": PROJECT_ROOT / "Data_sets" / "adult" / "adult.data",
        }
        return defaults.get(self.name)


@dataclass(frozen=True)
class LoadedDataset:
    """Canonical dataset representation consumed by the workflow."""

    features: pd.DataFrame
    target: pd.Series
    name: str
    target_name: str


ADULT_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
    "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
    "hours_per_week", "native_country", "income",
]


def _load_titanic(path: Path, target: str) -> LoadedDataset:
    frame = pd.read_csv(path)
    if target not in frame.columns:
        raise ValueError(f"Target column {target!r} is not present in {path}")
    return LoadedDataset(frame.drop(columns=[target]), frame[target].copy(), "titanic", target)


def _load_adult(path: Path, target: str) -> LoadedDataset:
    frame = pd.read_csv(path, names=ADULT_COLUMNS, skipinitialspace=True, na_values="?")
    frame = frame.dropna(subset=["income"])
    frame["income"] = frame["income"].astype(str).str.strip()
    if target not in frame.columns:
        raise ValueError(f"Target column {target!r} is not present in the Adult schema")
    return LoadedDataset(frame.drop(columns=[target]), frame[target].copy(), "adult", target)


def _load_generic_csv(path: Path, target: str) -> LoadedDataset:
    features, labels = load_csv(path, target)
    return LoadedDataset(features, labels, "csv", target)


def load_dataset(config: DatasetConfig) -> LoadedDataset:
    """Load a named preset or generic CSV into a canonical representation."""
    path = config.resolved_path()
    if path is None:
        raise ValueError(f"Dataset {config.name!r} needs a path")
    if not path.exists():
        raise FileNotFoundError(f"Dataset file does not exist: {path}")
    target = config.target or {"titanic": "Survived", "adult": "income"}.get(config.name)
    if not target:
        raise ValueError(f"Provide target for custom dataset {config.name!r}")
    loaders: dict[str, Callable[[Path, str], LoadedDataset]] = {
        "titanic": _load_titanic,
        "adult": _load_adult,
        "csv": _load_generic_csv,
    }
    try:
        return loaders[config.name](path, target)
    except KeyError as exc:
        raise ValueError(f"Unknown dataset adapter {config.name!r}; use titanic, adult, or csv") from exc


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

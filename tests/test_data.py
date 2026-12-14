from pathlib import Path

from ds_system.data import DatasetConfig, load_dataset


ROOT = Path(__file__).parents[1]


def test_titanic_adapter_uses_canonical_schema():
    loaded = load_dataset(DatasetConfig(name="titanic"))
    assert loaded.target_name == "Survived"
    assert len(loaded.features) == len(loaded.target)
    assert "Survived" not in loaded.features.columns


def test_adult_adapter_strips_whitespace_and_maps_columns():
    loaded = load_dataset(DatasetConfig(name="adult"))
    assert loaded.target_name == "income"
    assert set(loaded.target.unique()) <= {"<=50K", ">50K", "<=50K.", ">50K."}
    assert "income" not in loaded.features.columns

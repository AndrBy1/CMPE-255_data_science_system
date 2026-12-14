import pandas as pd
from inspect import signature

from ds_system.modeling import build_preprocessor, select_model, _logistic_supports_alpha


def sample_data():
    X = pd.DataFrame({"age": [20, 21, 40, 41, 25, 26, 50, 51, 30, 31, 60, 61], "city": ["a", "a", "b", "b"] * 3})
    y = pd.Series([0, 0, 1, 1] * 3)
    return X, y


def test_preprocessing_is_inside_fitted_model_pipeline():
    X, y = sample_data()
    result = select_model(X, y, ["age"], ["city"])
    assert list(result.pipeline.named_steps) == ["preprocess", "model"]
    assert result.model_name in {"LogisticRegression", "RandomForestClassifier"}
    assert set(result.candidate_scores) == {"LogisticRegression", "RandomForestClassifier"}
    regularization_key = "model__alpha" if _logistic_supports_alpha() else "model__C"
    assert regularization_key in result.best_params
    assert "imputer" in result.pipeline.named_steps["preprocess"].transformers_[0][1].named_steps
    assert "one_hot" in result.pipeline.named_steps["preprocess"].transformers_[1][1].named_steps


def test_selection_contract_only_records_training_rows():
    X, y = sample_data()
    result = select_model(X.iloc[:8], y.iloc[:8], ["age"], ["city"])
    assert result.n_training_rows == 8
    assert not hasattr(result, "X_holdout")


def test_model_selection_api_has_no_holdout_argument():
    # The API boundary makes accidental hold-out tuning difficult to introduce.
    assert "X_holdout" not in signature(select_model).parameters
    assert "y_holdout" not in signature(select_model).parameters

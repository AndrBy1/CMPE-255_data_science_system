from pathlib import Path

from ds_system.data import DatasetConfig
from ds_system.graph import build_graph
from ds_system.modeling import select_model as real_select_model
import ds_system.graph as graph_module


FIXTURE = Path(__file__).parent / "fixtures" / "tiny_titanic.csv"


def test_graph_runs_complete_tabular_workflow(monkeypatch):
    config = DatasetConfig(name="csv", path=FIXTURE, target="survived", test_size=0.2)
    observed = {}

    def recording_select_model(X_train, y_train, numeric, categorical, random_state):
        observed["train_indices"] = set(X_train.index)
        return real_select_model(X_train, y_train, numeric, categorical, random_state)

    monkeypatch.setattr(graph_module, "select_model", recording_select_model)

    result = build_graph().invoke({"dataset_config": config, "random_state": 7})

    assert result["profile"]["rows"] == 20
    assert result["plan_source"] == "deterministic"
    assert result["plan"] == ["load", "profile", "split", "select", "evaluate", "critique"]
    assert result["selection_summary"]["n_training_rows"] == 16
    assert set(result["selection_summary"]["candidate_scores"]) == {
        "LogisticRegression", "RandomForestClassifier"
    }
    assert set(result["metrics"]) == {"accuracy", "f1"}
    assert 0.0 <= result["metrics"]["accuracy"] <= 1.0
    assert 0.0 <= result["metrics"]["f1"] <= 1.0
    assert result["diagnostics"]["holdout_rows"] == 4
    assert observed["train_indices"].isdisjoint(set(result["X_holdout"].index))
    assert len(observed["train_indices"]) == result["selection_summary"]["n_training_rows"]
    assert len(result["diagnostics"]["confusion_matrix"]) == 2
    assert result["critique"]["status"] in {"go", "fix-first", "stop"}
    assert "llm_review" not in result["critique"]


def test_configuration_rejects_unimplemented_task():
    try:
        DatasetConfig(task="regression")
    except ValueError as exc:
        assert "binary_classification" in str(exc)
    else:
        raise AssertionError("Unsupported task was accepted")

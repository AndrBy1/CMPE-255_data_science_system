"""Baseline LangGraph workflow, designed for later specialist-agent nodes."""

from langgraph.graph import END, START, StateGraph

from .data import infer_feature_types, load_csv
from .eda import profile_frame
from .evaluation import evaluate_holdout, split_holdout
from .modeling import select_model
from .state import DataScienceState


def build_graph():
    graph = StateGraph(DataScienceState)

    def plan(state):
        return {"task": "binary_classification", "plan": ["load", "profile", "select", "evaluate"]}

    def load(state):
        X, y = load_csv(state["csv_path"], state["target"])
        numeric, categorical = infer_feature_types(X)
        return {"dataframe": X.assign(**{state["target"]: y}), "feature_names": X.columns.tolist(),
                "numeric_features": numeric, "categorical_features": categorical}

    def split(state):
        X = state["dataframe"].drop(columns=[state["target"]])
        y = state["dataframe"][state["target"]]
        X_train, X_holdout, y_train, y_holdout = split_holdout(X, y, state.get("random_state", 42))
        return {"X_train": X_train, "X_holdout": X_holdout, "y_train": y_train, "y_holdout": y_holdout}

    def profile(state):
        return {"profile": profile_frame(state["dataframe"])}

    def select(state):
        result = select_model(state["X_train"], state["y_train"], state["numeric_features"], state["categorical_features"], state.get("random_state", 42))
        return {"pipeline": result.pipeline, "selection_summary": {"best_params": result.best_params, "cv_score": result.cv_score, "n_training_rows": result.n_training_rows}}

    def evaluate(state):
        return {"metrics": evaluate_holdout(state["pipeline"], state["X_holdout"], state["y_holdout"])}

    graph.add_node("plan", plan).add_node("load", load).add_node("profile", profile).add_node("split", split).add_node("select", select).add_node("evaluate", evaluate)
    graph.add_edge(START, "plan").add_edge("plan", "load").add_edge("load", "profile").add_edge("profile", "split").add_edge("split", "select").add_edge("select", "evaluate").add_edge("evaluate", END)
    return graph.compile()

"""Baseline LangGraph workflow, designed for later specialist-agent nodes."""

from langgraph.graph import END, START, StateGraph

from .data import DatasetConfig, infer_feature_types, load_dataset
from .critic import run_llm_critic
from .diagnostics import classification_diagnostics, critique_run
from .eda import profile_frame
from .evaluation import evaluate_holdout, split_holdout
from .modeling import select_model
from .planner import build_plan
from .state import DataScienceState


def build_graph():
    graph = StateGraph(DataScienceState)

    def plan(state):
        config = state.get("dataset_config")
        result = build_plan(config, state["profile"], state["feature_names"])
        return {"task": getattr(config, "task", "binary_classification"), "plan": result.steps,
                "plan_source": result.source, "planner_message": result.message}

    def load(state):
        config = state.get("dataset_config")
        if config is None:
            config = DatasetConfig(
                name="csv", path=state["csv_path"], target=state["target"],
                random_state=state.get("random_state", 42),
            )
        loaded = load_dataset(config)
        X, y = loaded.features, loaded.target
        numeric, categorical = infer_feature_types(X)
        return {"dataframe": X.assign(**{loaded.target_name: y}), "target": loaded.target_name,
                "feature_names": X.columns.tolist(),
                "numeric_features": numeric, "categorical_features": categorical}

    def split(state):
        X = state["dataframe"].drop(columns=[state["target"]])
        y = state["dataframe"][state["target"]]
        config = state.get("dataset_config")
        test_size = getattr(config, "test_size", 0.2)
        X_train, X_holdout, y_train, y_holdout = split_holdout(X, y, state.get("random_state", 42), test_size)
        return {"X_train": X_train, "X_holdout": X_holdout, "y_train": y_train, "y_holdout": y_holdout}

    def profile(state):
        return {"profile": profile_frame(state["dataframe"])}

    def select(state):
        result = select_model(state["X_train"], state["y_train"], state["numeric_features"], state["categorical_features"], state.get("random_state", 42))
        return {"pipeline": result.pipeline, "selection_summary": {
            "best_params": result.best_params,
            "cv_score": result.cv_score,
            "n_training_rows": result.n_training_rows,
            "model_name": result.model_name,
            "candidate_scores": result.candidate_scores,
        }}

    def evaluate(state):
        metrics = evaluate_holdout(state["pipeline"], state["X_holdout"], state["y_holdout"])
        diagnostics = classification_diagnostics(state["pipeline"], state["X_holdout"], state["y_holdout"])
        return {"metrics": metrics, "diagnostics": diagnostics}

    def critique(state):
        verdict = critique_run(state["metrics"], state["diagnostics"], state["profile"])
        config = state.get("dataset_config")
        if getattr(config, "critic_enabled", False):
            verdict["llm_review"] = run_llm_critic(
                getattr(config, "ollama_model", "llama3.2:latest"),
                state["metrics"], state["diagnostics"], state["profile"], state["selection_summary"],
            )
        return {"critique": verdict}

    graph.add_node("load", load).add_node("profile", profile).add_node("plan", plan).add_node("split", split).add_node("select", select).add_node("evaluate", evaluate).add_node("critique", critique)
    graph.add_edge(START, "load").add_edge("load", "profile").add_edge("profile", "plan").add_edge("plan", "split").add_edge("split", "select").add_edge("select", "evaluate").add_edge("evaluate", "critique").add_edge("critique", END)
    return graph.compile()

# Multiagent Data Science System

This is a deliberately small foundation for an end-to-end, multiagent data science system. It uses LangGraph to coordinate typed workflow state and scikit-learn to keep preprocessing, model selection, and evaluation reproducible.

The current slice supports a CSV-based binary classification workflow. It is intentionally not a complete autonomous data scientist yet: the graph has clear extension points for specialist agents, richer EDA, feature engineering, reflection, artifact storage, and an Ollama-backed planner.

## Quick start

```bash
python -m pip install -e '.[dev]'
pytest
python -m ds_system.cli --csv data/titanic.csv --target survived
```

The CSV command is a framework entry point, not a promise that every dataset needs no configuration. `--target` identifies the label; future work can add schema hints, task inference, and dataset-specific adapters.

## Design boundaries

- All learned preprocessing is inside the sklearn `Pipeline` / `ColumnTransformer`.
- The hold-out set is created once and is only passed to final evaluation.
- Cross-validation and hyperparameter selection receive training data only.
- LangGraph nodes communicate through a typed state object, making specialist agents replaceable.
- Ollama is optional and is not needed to run the deterministic baseline.

See `src/ds_system/graph.py` and `src/ds_system/state.py` for the main extension points.

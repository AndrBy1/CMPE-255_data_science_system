# Multiagent Data Science System

This is a deliberately small foundation for an end-to-end, multiagent data science system. It uses LangGraph to coordinate typed workflow state and scikit-learn to keep preprocessing, model selection, and evaluation reproducible.

The current slice supports a CSV-based binary classification workflow. It is intentionally not a complete autonomous data scientist yet: the graph has clear extension points for specialist agents, richer EDA, feature engineering, reflection, artifact storage, and an Ollama-backed planner.

## Quick start

```bash
python -m pip install -e '.[dev]'
pytest
python -m ds_system.cli --dataset titanic
python -m ds_system.cli --dataset adult
python -m ds_system.cli --dataset csv --path data/my_data.csv --target label
python -m ds_system.cli --dataset titanic --planner --ollama-model llama3.2:latest
python -m ds_system.cli --dataset titanic --critic --ollama-model llama3.2:latest
```

The adapters currently use the repository's `Data_sets/` files for Titanic and Adult Income. `--target` identifies the label for custom CSV data; future work can add schema hints, task inference, and train/test-file handling.

## Design boundaries

- All learned preprocessing is inside the sklearn `Pipeline` / `ColumnTransformer`.
- The hold-out set is created once and is only passed to final evaluation.
- Cross-validation and hyperparameter selection receive training data only.
- Baseline model selection compares logistic regression and random forest using the same pipeline boundary.
- A deterministic post-evaluation critic emits `go`, `fix-first`, or `stop` with reasons and recommendations.
- LangGraph nodes communicate through a typed state object, making specialist agents replaceable.
- Ollama is optional and is not needed to run the deterministic baseline.
- `--planner` enables an Ollama planning node; invalid or unavailable responses automatically fall back to the fixed safe plan.
- `--critic` enables an Ollama review specialist after evaluation; its narrative review is attached to the result but cannot override the deterministic verdict.

See `src/ds_system/graph.py` and `src/ds_system/state.py` for the main extension points.

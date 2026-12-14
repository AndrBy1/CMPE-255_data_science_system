"""Small CLI for exercising the baseline graph."""

import argparse

from .data import DatasetConfig
from .graph import build_graph


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["titanic", "adult", "csv"], default="titanic")
    parser.add_argument("--path", help="Path for --dataset csv, or an override for a preset")
    parser.add_argument("--target", help="Target column; inferred for Titanic and Adult")
    parser.add_argument("--csv", dest="legacy_csv", help=argparse.SUPPRESS)
    parser.add_argument("--planner", action="store_true", help="Use Ollama for plan generation when available")
    parser.add_argument("--critic", action="store_true", help="Use Ollama for post-evaluation review when available")
    parser.add_argument("--ollama-model", default="llama3.2:latest")
    args = parser.parse_args()
    if args.legacy_csv:
        config = DatasetConfig(name="csv", path=args.legacy_csv, target=args.target,
                               planner_enabled=args.planner, critic_enabled=args.critic,
                               ollama_model=args.ollama_model)
    else:
        config = DatasetConfig(name=args.dataset, path=args.path, target=args.target,
                               planner_enabled=args.planner, critic_enabled=args.critic,
                               ollama_model=args.ollama_model)
    result = build_graph().invoke({"dataset_config": config, "random_state": config.random_state})
    print({
        "plan": result["plan"],
        "plan_source": result["plan_source"],
        "metrics": result["metrics"],
        "selection": result["selection_summary"],
        "critique": result["critique"],
    })


if __name__ == "__main__":
    main()

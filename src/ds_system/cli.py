"""Small CLI for exercising the baseline graph."""

import argparse

from .graph import build_graph


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--target", required=True)
    args = parser.parse_args()
    result = build_graph().invoke({"csv_path": args.csv, "target": args.target, "random_state": 42})
    print({"metrics": result["metrics"], "selection": result["selection_summary"]})


if __name__ == "__main__":
    main()

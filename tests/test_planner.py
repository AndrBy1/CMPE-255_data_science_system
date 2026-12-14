from ds_system.planner import DEFAULT_PLAN, build_plan, parse_plan_response
from ds_system.data import DatasetConfig


def test_planner_parses_only_the_required_safe_steps():
    response = '{"steps": ["load", "profile", "split", "select", "evaluate", "critique"]}'
    assert parse_plan_response(response) == DEFAULT_PLAN
    assert parse_plan_response('{"steps": ["delete_data"]}') is None


def test_planner_falls_back_without_ollama():
    result = build_plan(DatasetConfig(), {"rows": 10}, ["age"])
    assert result.steps == DEFAULT_PLAN
    assert result.source == "deterministic"

"""Optional Ollama-backed planning with a deterministic fallback."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


DEFAULT_PLAN = ["load", "profile", "split", "select", "evaluate", "critique"]


@dataclass(frozen=True)
class PlanResult:
    steps: list[str]
    source: str
    message: str | None = None


def _fallback_plan(message: str | None = None) -> PlanResult:
    return PlanResult(DEFAULT_PLAN.copy(), "deterministic", message)


def parse_plan_response(content: str) -> list[str] | None:
    """Parse a model response while enforcing the graph's safe step vocabulary."""
    try:
        payload: Any = json.loads(content)
    except json.JSONDecodeError:
        start, end = content.find("["), content.rfind("]")
        if start < 0 or end <= start:
            return None
        try:
            payload = json.loads(content[start : end + 1])
        except json.JSONDecodeError:
            return None
    if isinstance(payload, dict):
        payload = payload.get("steps")
    if not isinstance(payload, list) or not all(isinstance(step, str) for step in payload):
        return None
    allowed = set(DEFAULT_PLAN)
    steps = [step for step in payload if step in allowed]
    required = {"load", "profile", "split", "select", "evaluate", "critique"}
    if set(steps) != required or len(steps) != len(required):
        return None
    return steps


def build_plan(
    config: Any,
    profile: dict[str, Any],
    feature_names: list[str],
) -> PlanResult:
    """Ask Ollama for an execution ordering, or safely use the baseline plan."""
    if not getattr(config, "planner_enabled", False):
        return _fallback_plan()

    model_name = getattr(config, "ollama_model", "llama3.2:latest")
    prompt = (
        "You are a planning agent for a tabular binary classification workflow.\n"
        "Return JSON only with this exact shape: {\"steps\": [..]}.\n"
        f"The steps must be all of these exactly once: {', '.join(DEFAULT_PLAN)}.\n"
        "Do not add tools, code, or steps.\n"
        f"Dataset: {getattr(config, 'name', 'unknown')}\n"
        f"Target: {getattr(config, 'target', None)}\n"
        f"Profile: {json.dumps(profile, default=str)}\n"
        f"Features: {json.dumps(feature_names)}"
    )
    try:
        from langchain_ollama import ChatOllama

        response = ChatOllama(model=model_name, temperature=0).invoke(prompt)
        content = response.content if isinstance(response.content, str) else str(response.content)
        steps = parse_plan_response(content)
        if steps is None:
            return _fallback_plan("Ollama returned an invalid plan; used the deterministic plan")
        return PlanResult(steps, f"ollama:{model_name}")
    except Exception as exc:  # Optional integration must not break the baseline workflow.
        return _fallback_plan(f"Ollama planner unavailable: {type(exc).__name__}")
